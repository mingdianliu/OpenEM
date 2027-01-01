# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Ferrites in a static field against closed forms, on both solvers: a wave along the field, whose two
circular parts run at speeds of their own, one across it, the loss at the resonance, and the energy in a
closed box."""
import importlib.util
import pathlib

import numpy as np
import pytest

import openem
from openem import em
from openem.scene import from_simulation

F0 = em.C_0                                                        # a wavelength of 1 um
K0 = 2 * np.pi


@pytest.fixture(params=["cpu", "gpu"])
def engine(request, tmp_path, monkeypatch):
    """The solver a test runs on, and a working directory of its own."""
    from openem.nb import backend
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    return request.param


def ferrite(w0, wm, damping=0.0, bias=2):
    """A ferrite by its two rates over ``2 pi F0``; a negative ``w0`` is a field against the axis ``bias``."""
    unit = 2 * np.pi * F0 / (1.76085963e11 * 1e12 * em.MU_0)           # A/um
    field = [0.0, 0.0, 0.0]
    field[bias] = w0 * unit
    return em.Ferrite(saturation=wm * unit, bias=field, line_width=2 * damping * unit, frequency=F0)


def layer(eps, mu, d, k0=K0):
    """``(r, t)`` of a layer in empty space at normal incidence, between its two faces."""
    n, z = np.sqrt(eps * mu + 0j), np.sqrt(mu / eps + 0j)
    n, z = (n, z) if n.imag >= 0 else (-n, -z)
    r0, turn = (z - 1) / (z + 1), np.exp(1j * k0 * n * d)
    return r0 * (1 - turn ** 2) / (1 - r0 ** 2 * turn ** 2), (1 - r0 ** 2) * turn / (1 - r0 ** 2 * turn ** 2)


def sent(structures, dl, along, pol, points, size=3.0, high=None):
    """The E across ``along``, the axis of the wave, at ``points`` on it, ``(number of points, 2)``: first
    along the axis after it in the cyclic order. ``pol`` is the one of the two that is sent."""
    u, v = (along + 1) % 3, (along + 2) % 3
    def at(z):
        return tuple(z if a == along else 0.0 for a in range(3))
    flat = tuple(0.0 if a == along else em.inf for a in range(3))
    # the angle of E is counted from the first of the two other axes in the order x, y, z
    first = min(u, v)
    source = em.PlaneWave(center=at(-size / 2 + 0.4), size=flat, direction="+",
                          pol_angle=0.0 if (u, v)[pol] == first else np.pi / 2,
                          source_time=em.GaussianPulse(freq0=F0, fwidth=0.1 * F0))
    sides = [em.Boundary.periodic()] * 3
    sides[along] = em.Boundary(minus=em.PML(num_layers=20), plus=high or em.PML(num_layers=20))
    sim = em.Simulation(
        size=at(size), run_time=6e-13, shutoff=1e-7, grid_spec=em.GridSpec.uniform(dl=dl),
        boundary_spec=em.BoundarySpec(**dict(zip("xyz", sides))), structures=structures, sources=[source],
        monitors=[em.FieldMonitor(name=f"p{i}", center=at(z), size=(0, 0, 0), freqs=[F0])
                  for i, z in enumerate(points)])
    data = openem.run(sim, verbose=False)
    return np.array([[complex(np.ravel(getattr(data[f"p{i}"], "E" + "xyz"[a]).values)[0]) for a in (u, v)]
                     for i in range(len(points))])


def jones(made, d, along, dl, shift=0.0):
    """``(r, t)``, each ``(2, 2)``: the field along u and v for a wave sent along u, and along v."""
    box = em.Structure(geometry=em.Box(center=[shift if a == along else 0.0 for a in range(3)],
                                       size=[d if a == along else em.inf for a in range(3)]), medium=made)
    points = (-0.75, 0.9)
    r, t = np.zeros((2, 2), complex), np.zeros((2, 2), complex)
    for pol in (0, 1):
        full, empty = (sent(st, dl, along, pol, points) for st in ([box], []))
        r[:, pol] = (full[0] - empty[0]) / empty[0, pol] * np.exp(2j * K0 * (-0.75 + d / 2 - shift))
        t[:, pol] = full[1] / empty[1, pol] * np.exp(1j * K0 * d)
    return r, t


def expected(made, d, along):
    """The same from the formulas. Along the static field the waves are ``E_u +- i E_v``, with the
    permeabilities ``mu +- i mu_uv``; across it H lies along the field, which takes no part, or across it,
    and then the wave sees ``det / mu`` of the two entries across the field."""
    tensor, u, v = made.permeability.tensor(F0), (along + 1) % 3, (along + 2) % 3
    out = np.zeros((2, 2, 2), complex)
    if made.permeability.axis == along:
        for sign in (1, -1):                                       # H_v = i s H_u, E_u + i s E_v = 0
            way = np.array([1.0, 1j * sign])
            mu = tensor[u, u] + 1j * sign * tensor[u, v]
            part = np.outer(way, way.conj()) / 2
            out += np.array(layer(made.permittivity, mu, d))[:, None, None] * part
        return out
    for pol, h in ((0, v), (1, u)):                                # E along u has its H along v
        other = ({0, 1, 2} - {h, along}).pop()
        if made.permeability.axis == h:
            mu = 1.0
        else:
            assert made.permeability.axis == other
            mu = tensor[h, h] - tensor[h, along] * tensor[along, h] / tensor[along, along]
        out[:, pol, pol] = layer(made.permittivity, mu, d)
    return out


@pytest.mark.parametrize("w0, wm, damping", [(1.8, 0.9, 0.0), (-0.4, 0.5, 0.02), (1.0, 0.3, 0.05)],
                         ids=["above", "below, field turned round", "at the resonance"])
@pytest.mark.parametrize("bias, along", [(2, 2), (0, 0), (0, 2), (1, 2), (2, 1)])
def test_a_layer(w0, wm, damping, bias, along, engine):
    """Every entry of the reflection and the transmission, amplitude and phase, with the surfaces on grid
    lines and a third of a cell from them."""
    made, d = em.Medium(permittivity=3.0, permeability=ferrite(w0, wm, damping, bias)), 0.4
    want = expected(made, d, along)
    cells = (0.02, 0.01) if engine == "gpu" else (0.04, 0.02)          # the one on the CPU takes longer
    for shift in (0.0, cells[0] / 3):
        off = [np.abs(np.array(jones(made, d, along, dl, shift)) - want).max() for dl in cells]
        print(f"FERRITE|{engine}|layer w0 {w0} wm {wm} a {damping} field {bias} wave {along} {shift:.3f}|"
              f"{off[0]:.4f} {off[1]:.4f}|lost {1 - np.sum(np.abs(want[:, :, 0]) ** 2):.3f}")
        rate = 0.6 if shift else 0.35 if engine == "gpu" else 0.5
        assert off[1] < 2 * cells[1] and off[1] < rate * off[0]


def test_the_two_circular_waves_in_a_ferrite(engine):
    """Their wave numbers from the field at two points deep in it, and the turn of the plane of the wave."""
    made = em.Medium(permittivity=3.0, permeability=ferrite(1.8, 0.9, 0.01))
    half = em.Structure(geometry=em.Box(center=(0, 0, 50), size=(em.inf, em.inf, 100.6)), medium=made)
    a, b = sent([half], 0.01, 2, 0, (0.0, 0.3), size=6.0, high=em.Absorber(num_layers=150))
    tensor = made.permeability.tensor(F0)
    for sign in (1, -1):
        way = np.array([1.0, -1j * sign])
        got = -1j * np.log((way @ b) / (way @ a)) / 0.3
        want = K0 * np.sqrt(3.0 * (tensor[0, 0] + 1j * sign * tensor[0, 1]))
        got += 2 * np.pi / 0.3 * np.round((want - got).real * 0.3 / (2 * np.pi))
        print(f"FERRITE|{engine}|circular wave {sign}|{got:.4f} of {want:.4f}")
        assert abs(got - want) < 2e-3 * abs(want)


def around_a_rod(made, radius, source, points, k0=K0):
    """E along a round rod of a ferrite with the field along it, over that without the rod, beside a line
    current at the distance ``source`` on the x axis. In the rod, with ``E = J_n(k r) exp(i n p)`` and the
    permeability ``m`` on the diagonal and ``g`` beside it, ``k^2 = k0^2 eps (m^2 + g^2) / m`` and H along p
    goes as ``(m dE/dr - i n g E / r) / (m^2 + g^2)``; there and outside E and that H agree at the surface."""
    from scipy.special import h1vp, hankel1, jv, jvp
    m, g = made.permeability.tensor(F0)[0, :2]
    k, n = k0 * np.sqrt(made.permittivity * (m ** 2 + g ** 2) / m), np.arange(-25, 26)
    slope = (m * k * jvp(n, k * radius) / jv(n, k * radius) - 1j * n * g / radius) / (m ** 2 + g ** 2)
    sent = (k0 * jvp(n, k0 * radius) - slope * jv(n, k0 * radius)) / (
        slope * hankel1(n, k0 * radius) - k0 * h1vp(n, k0 * radius))
    out = []
    for x, y in points:
        r, p = np.hypot(x, y), np.arctan2(y, x)
        scattered = np.sum(sent * hankel1(n, k0 * r) * hankel1(n, k0 * source) * np.exp(1j * n * p))
        out.append(1 + scattered / hankel1(0, k0 * np.hypot(x - source, y)))
    return np.array(out)


@pytest.mark.parametrize("w0, wm, damping", [(1.8, 0.9, 0.0), (-0.4, 0.5, 0.02)])
def test_a_round_rod(w0, wm, damping, engine):
    """Its surface cuts the cells at every angle. What goes to one side differs from what goes to the
    other, by which way the field points."""
    made, radius = em.Medium(permittivity=3.0, permeability=ferrite(w0, wm, damping)), 0.4
    points = [(-0.8, 0.0), (0.0, 0.8), (0.0, -0.8), (-0.6, 0.6), (-0.6, -0.6)]
    want = around_a_rod(made, radius, 0.9, points)
    rod = em.Structure(geometry=em.Cylinder(radius=radius, length=em.inf, axis=2), medium=made)
    off = []
    for dl in (0.02, 0.01) if engine == "gpu" else (0.04, 0.02):
        full, empty = (openem.run(em.Simulation(
            size=(2.4, 2.4, 0), run_time=2e-13, shutoff=1e-7, grid_spec=em.GridSpec.uniform(dl=dl),
            boundary_spec=em.BoundarySpec(x=em.Boundary.pml(), y=em.Boundary.pml(), z=em.Boundary.periodic()),
            structures=structures,
            sources=[em.PointDipole(center=(0.9, 0, 0), polarization="Ez",
                                    source_time=em.GaussianPulse(freq0=F0, fwidth=0.1 * F0))],
            monitors=[em.FieldMonitor(name=f"p{i}", center=(x, y, 0), size=(0, 0, 0), freqs=[F0])
                      for i, (x, y) in enumerate(points)]), verbose=False) for structures in ([rod], []))
        got = np.array([complex(np.ravel(full[f"p{i}"].Ez.values / empty[f"p{i}"].Ez.values)[0])
                        for i in range(len(points))])
        off.append(np.abs(got - want).max())
    print(f"FERRITE|{engine}|rod w0 {w0}|{off[0]:.4f} {off[1]:.4f} of {np.round(want, 3)}")
    assert abs(want[1] - want[2]) > 0.05
    assert off[1] < (0.02 if engine == "gpu" else 0.06) and off[1] < 0.6 * off[0]


def _box(medium, **more):
    """A ball of a ferrite, off the middle, in a closed metal box with cells of two sizes."""
    ball = em.Structure(geometry=em.Sphere(center=(0.03, -0.05, 0.02), radius=0.27), medium=medium)
    return em.Simulation(**{**dict(
        size=(0.8, 0.9, 1.0), run_time=2e-14, shutoff=0, structures=[ball],
        boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary()),
        grid_spec=em.GridSpec(grid_x=em.UniformGrid(dl=0.05), grid_y=em.UniformGrid(dl=0.05),
                              grid_z=em.CustomGrid(dl=(0.1,) * 3 + (0.05,) * 8 + (0.1,) * 3)),
        sources=[em.PointDipole(center=(0.21, 0.11, -0.31), polarization="Ex",
                                source_time=em.GaussianPulse(freq0=F0, fwidth=0.5 * F0))],
        monitors=[em.FieldTimeMonitor(name="all", size=(0.7, 0.8, 0.8), interval=10, colocate=False)]),
        **more})


def test_the_energy_in_a_closed_box_neither_grows_nor_falls(engine):
    """Without damping the field in a box goes on for ever, once the magnetization has its part of it."""
    sim = _box(em.Medium(permittivity=2.0, permeability=ferrite(0.3, 2.5, bias=1)), run_time=3e-12)
    data = openem.run(sim, verbose=False)["all"]
    square = sum(np.sum(getattr(data, name).values ** 2, axis=(0, 1, 2)) * scale for name, scale in (
        ("Ex", em.EPSILON_0), ("Ey", em.EPSILON_0), ("Ez", em.EPSILON_0),
        ("Hx", em.MU_0), ("Hy", em.MU_0), ("Hz", em.MU_0)))
    part = square.size // 8
    power = np.array([np.mean(square[k * part:(k + 1) * part]) for k in range(8)])
    print(f"FERRITE|{engine}|box, {10 * square.size} steps|{power / power[0]}")
    assert power.max() == power[0] and power[4:].max() < 1.1 * power[4:].min()


def test_a_step_keeps_the_energy():
    """That of openem.scene.gyrotropy, with a B that stands still: every term of M that turns."""
    from openem import cpu_solver
    scene = from_simulation(_box(em.Medium(permeability=ferrite(0.3, 2.5, bias=1))))
    t, rng = scene.gyrotropy, np.random.default_rng(2)
    state = cpu_solver._gyrotropy(scene)
    state.mag[:] = rng.normal(size=state.mag.shape)
    state.s[:] = np.add.reduceat(t.weight * state.mag.ravel()[t.slot], t.ofs[:-1])
    h = [rng.normal(size=scene.shape).astype(np.float32) for _ in range(3)]
    state.prev[:] = np.array([h[c].ravel()[i] for c, i in zip(t.comp, t.cell)])
    faces = np.append(state.prev + state.s, 0.0)[state.faces]
    b = 0.5 * (faces[:, ::2] + faces[:, 1::2])

    def energy():
        return 0.5 * np.sum((t.inner + (t.w0 / t.wm)[:, None]) * state.mag ** 2, axis=1) - np.sum(
            b * state.mag, axis=1)
    before = energy()
    for _ in range(100):
        cpu_solver._precess(state, h)
    assert np.allclose(energy(), before, atol=2e-3)


def test_the_table_keeps_the_mean_of_a_cell_and_the_two_halves_apart():
    """The step turns a field into no power: what M takes from B over the volume of the cells is what H
    gives back over that of the faces."""
    scene = from_simulation(_box(em.Medium(permeability=ferrite(1.0, 1.0))))
    t, rng = scene.gyrotropy, np.random.default_rng(1)
    stiff, volume = t.holds(scene.grid)
    fill = stiff / (t.inner + (t.w0 / t.wm)[:, None]).ravel()       # volume of the ferrite in the cell
    b, m = rng.normal(size=t.comp.size), rng.normal(size=2 * t.w0.size)
    given = np.sum(volume * b * np.add.reduceat(t.weight * m[t.slot], t.ofs[:-1]))
    faces = np.append(b, 0.0)[t.faces]
    taken = np.sum(fill.reshape(-1, 2) * m.reshape(-1, 2) * 0.5 * (faces[:, ::2] + faces[:, 1::2]))
    assert given == pytest.approx(taken, rel=1e-9)
    assert t.inner.min() > 0 and t.inner.max() <= 1 + 1e-12
    assert np.isclose(fill[::2].sum(), 4 / 3 * np.pi * 0.27e-6 ** 3, rtol=0.02)


def test_a_scene_keeps_its_ferrites(tmp_path):
    from openem import serialize
    scene = from_simulation(_box(em.Medium(permeability=ferrite(1.0, 1.0, 0.1))))
    serialize.save(scene, tmp_path / "scene.npz")
    again = serialize.load(tmp_path / "scene.npz").gyrotropy
    for name in serialize._GYROTROPY_FIELDS:
        assert np.array_equal(getattr(again, name), getattr(scene.gyrotropy, name)), name
    assert from_simulation(_box(em.Medium(permittivity=2.0))).gyrotropy is None


def test_the_permeability_tensor():
    """Of Pozar's chapter 9: ``mu = 1 + w0 wm / (w0^2 - w^2)``, ``k = w wm / (w0^2 - w^2)``; the full width
    at half height of the loss over the static field is the line width."""
    got = ferrite(1.5, 0.8).tensor(F0)
    mu, k = 1 + 1.5 * 0.8 / (1.5 ** 2 - 1), 0.8 / (1.5 ** 2 - 1)
    assert np.allclose(got, [[mu, 1j * k, 0], [-1j * k, mu, 0], [0, 0, 1]]) or np.allclose(
        got, [[mu, -1j * k, 0], [1j * k, mu, 0], [0, 0, 1]])
    assert np.allclose(ferrite(-1.5, 0.8).tensor(F0), got.T)
    fields = np.linspace(0.9, 1.1, 2001)
    loss = np.array([ferrite(w0, 0.1, 0.01).tensor(F0)[0, 0].imag for w0 in fields])
    wide = fields[loss > loss.max() / 2]
    assert wide[-1] - wide[0] == pytest.approx(0.02, rel=0.02)


def test_what_is_refused():
    with pytest.raises(ValueError, match="along x, y or z"):
        em.Ferrite(saturation=1.0, bias=(1.0, 1.0, 0.0))
    with pytest.raises(ValueError, match="line_width"):
        em.Ferrite(saturation=1.0, bias=(1.0, 0.0, 0.0), line_width=0.1)
    with pytest.raises(ValueError, match="magnetic_conductivity"):
        em.Medium(permeability=ferrite(1, 1), magnetic_conductivity=1.0)
    made = em.Medium(permeability=ferrite(1, 1))
    with pytest.raises(NotImplementedError, match="symmetry plane"):
        from_simulation(_box(made, symmetry=(1, 0, 0)))
    with pytest.raises(NotImplementedError, match="matched layer"):
        from_simulation(_box(made, size=(0.5, 0.4, 1.0), boundary_spec=em.BoundarySpec.all_sides(em.PML())))
    with pytest.raises(NotImplementedError, match="Bloch"):
        from_simulation(_box(made, boundary_spec=em.BoundarySpec(
            x=em.Boundary.bloch(0.2), y=em.Boundary.pec(), z=em.Boundary.pec())))
    # before the run and not when its results are put together
    plane = dict(center=(0, 0, 0), size=(em.inf, em.inf, 0), freqs=[F0], name="m")
    for monitor, why in ((em.ModeMonitor(**plane), "mode in a cross-section"),
                         (em.MediumMonitor(**plane), "MediumMonitor")):
        with pytest.raises(NotImplementedError, match=why):
            from_simulation(_box(made, monitors=[monitor]))
    from openem import gradient
    with pytest.raises(NotImplementedError, match="permeability"):
        gradient.sensitivity(_box(made), lambda data: 0.0)


@pytest.mark.parametrize("sides", ["pec", "pmc", "periodic"])
def test_no_kernel_leaves_its_arrays(sides, tmp_path, monkeypatch):
    """A domain full of a ferrite, or of a magnetic medium with a resonance: its first and last cells are
    magnetic too. Every access of every kernel is checked (tools/check_bounds.py)."""
    pytest.importorskip("cupy")
    from openem.nb import backend
    path = pathlib.Path(__file__).resolve().parents[1] / "tools" / "check_bounds.py"
    described = importlib.util.spec_from_file_location("check_bounds", path)
    tool = importlib.util.module_from_spec(described)
    described.loader.exec_module(tool)
    monkeypatch.setenv("OPENEM_ENGINE", "gpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    resonance = em.Lorentz(eps_inf=1.5, coeffs=[(1.0, 1.2 * F0, 0.1 * F0)])
    ferrites = (ferrite(1.0, 1.0, 0.1), ferrite(1.0, 1.0, bias=0))      # refused at a magnetic wall
    for mu in (resonance, 2.0, *(ferrites if sides != "pmc" else ())):
        made = em.Medium(permeability=mu)
        everywhere = em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=made)
        end = getattr(em.Boundary, sides)()
        sim = _box(made, structures=[everywhere], boundary_spec=em.BoundarySpec(x=end, y=end, z=end))
        with tool.checking() as found:
            openem.run(sim, verbose=False)
        assert not found.problems, found.report()


def test_a_description_with_magnetic_materials():
    """Tesla and GHz in the description, A/um and Hz in the medium."""
    from openem import spec
    given = {"unit": "mm", "frequency": {"min": 9, "max": 11}, "materials": {
        "core": {"permittivity": 5, "permeability": 3, "magnetic_loss_tangent": 0.02},
        "ferrite": {"permittivity": 12.9, "ferrite": {
            "saturation": 0.3, "field": [0, 0, -0.2], "line_width": 0.004, "line_width_at": 10}}},
        "objects": [{"shape": "box", "center": [0, 0, 4], "size": [4, 4, 1], "material": "core"},
                    {"shape": "box", "center": [0, 0, 0], "size": [4, 4, 1], "material": "ferrite"}],
        "sources": [{"type": "dipole", "center": [0, 0, 2], "polarization": "x"}]}
    core, made = (st.medium for st in spec.build(given).sim.structures)
    assert core.mu_diagonal(10e9)[0] == pytest.approx(3 * (1 + 0.02j), rel=1e-6)
    w0, wm, damping = made.permeability.rates()
    assert w0 == pytest.approx(-1.76085963e11 * 0.2) and wm == pytest.approx(-1.76085963e11 * 0.3)
    assert damping == pytest.approx(-1.76085963e11 * 0.004 / (4 * np.pi * 10e9))
    for wrong in ({"saturation": 0.3, "field": [0, 1, 1]}, {"saturation": 0.3},
                  {"saturation": 0.3, "field": [0, 0, 1], "line_width": 0.1}):
        with pytest.raises(spec.SpecError, match="ferrite"):
            spec.normalize({**given, "materials": {"ferrite": {"permittivity": 2, "ferrite": wrong},
                                                   "core": {"permittivity": 2}}})
