# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Gradients of a simulation made with :mod:`openem.em`, held against differences of whole runs.

The runs are small and go through the numpy solver.
"""

import dataclasses

import numpy as np
import pytest

import openem.em as em
from openem import farfield, gradient, rf

F0 = 2.0e14


@pytest.fixture(autouse=True)
def on_the_cpu(monkeypatch):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def _block(params, **changed):
    """A block between a dipole and a point where the field is read. The parameters are its
    extent along x, its place along y, and its permittivity."""
    width, place, eps = params
    fields = dict(
        size=(1.6, 1.4, 1.4), run_time=1.5e-13, shutoff=1e-9,
        grid_spec=em.GridSpec.uniform(dl=0.05), boundary_spec=em.BoundarySpec.all_sides(em.PML()),
        structures=[em.Structure(geometry=em.Box(center=(0.03, place, 0), size=(width, 0.42, 0.33)),
                                 medium=em.Medium(permittivity=eps))],
        sources=[em.PointDipole(center=(-0.6, 0.02, 0.01), polarization="Ez",
                                source_time=em.GaussianPulse(freq0=F0, fwidth=4e13))],
        monitors=[em.FieldMonitor(center=(0.55, 0.11, 0.07), size=(0, 0, 0), freqs=[F0, 2.1e14],
                                  fields=["Ez"], name="there")])
    return em.Simulation(**{**fields, **changed})


def _power(data):
    e = data["there"].Ez.values.reshape(-1)
    return float(abs(e[0]) ** 2 + 0.3 * abs(e[1]) ** 2) * 1e-6


def test_the_field_at_a_point():
    params = np.array([0.37, 0.04, 3.0])
    value, slope = gradient.value_and_gradient(_block, params, _power)
    assert value > 0 and slope.shape == (3,)
    want = []
    for i, step in enumerate((5e-4, 5e-4, 2e-2)):
        ends = [_power(gradient._run(_block(params + sign * step * np.eye(3)[i]))) for sign in (1, -1)]
        want.append((ends[0] - ends[1]) / (2 * step))
    print("value", value, "adjoint", slope, "difference", want)
    np.testing.assert_allclose(slope, want, rtol=1e-3)


def _taper(params):
    """A strip waveguide with a block over it. The parameters are the length of the block along
    the waveguide and the width of the strip beside it, away from the source and the monitor."""
    length, width = params
    strip = em.Medium(permittivity=6.0)
    plane = dict(size=(0, 1.7, 1.5), mode_spec=em.ModeSpec(num_modes=1))
    return em.Simulation(
        size=(2.4, 1.8, 1.6), run_time=3e-13, shutoff=1e-8,
        grid_spec=em.GridSpec.uniform(dl=0.05), boundary_spec=em.BoundarySpec.all_sides(em.PML()),
        structures=[
            em.Structure(geometry=em.Box(size=(em.inf, 0.5, 0.3)), medium=strip),
            em.Structure(geometry=em.Box(center=(0.1, 0, 0), size=(0.6, width, 0.3)), medium=strip),
            em.Structure(geometry=em.Box(center=(0.1, 0.05, 0.35), size=(length, 0.4, 0.2)),
                         medium=strip)],
        sources=[em.ModeSource(center=(-0.9, 0, 0), direction="+", mode_index=0, **plane,
                               source_time=em.GaussianPulse(freq0=F0, fwidth=2e13))],
        monitors=[em.ModeMonitor(center=(0.85, 0, 0), freqs=[F0, 1.03 * F0], name="out", **plane),
                  em.ModeMonitor(center=(-1.0, 0, 0), freqs=[F0], name="back", **plane)])


def _passed(data):
    a = data["out"].amps.sel(direction="+", mode_index=0).values
    return float((a[0] * np.exp(1.2j)).real + 0.5 * (a[1] * np.exp(0.4j)).imag)


def _returned(data):
    return float(abs(data["back"].amps.sel(direction="-", mode_index=0).values[0]) ** 2)


@pytest.mark.parametrize("objective, near", [(_passed, 3e-3), (_returned, 3e-3)])
def test_the_amplitude_of_a_mode(objective, near):
    params = np.array([0.52, 0.71])
    value, slope = gradient.value_and_gradient(_taper, params, objective)
    want = []
    for i in range(2):
        ends = [objective(gradient._run(_taper(params + sign * 4e-4 * np.eye(2)[i])))
                for sign in (1, -1)]
        want.append((ends[0] - ends[1]) / 8e-4)
    print("value", value, "adjoint", slope, "difference", want)
    np.testing.assert_allclose(slope, want, atol=near * np.abs(want).max())


@pytest.mark.parametrize("polarization", [0, 1])
@pytest.mark.parametrize("flat, conjugated", [(1, True), (2, True), (2, False)])
def test_the_modes_of_a_plane_without_a_depth(flat, conjugated, polarization):
    """Two dimensions, where powers count per um along the axis without a size, a guide with a loss,
    and amplitudes with and without the conjugate."""
    across = 3 - flat
    layer = em.Boundary.pml(num_layers=10)
    sides = {"xyz"[a]: em.Boundary.periodic() if a == flat else layer for a in range(3)}

    def at(**where):
        """Three numbers from those along x, across the guide, and along the axis without a size."""
        out = [where["x"], 0.0, 0.0]
        out[across], out[flat] = where["across"], where["flat"]
        return out

    def design(p):
        plane, spec = at(x=0, across=1.4, flat=em.inf), em.ModeSpec(num_modes=2)
        guide = em.Structure(geometry=em.Box(size=at(x=em.inf, across=0.4, flat=em.inf)),
                             medium=em.Medium(permittivity=4.0, conductivity=0.02))
        block = em.Structure(geometry=em.Box(center=at(x=0.05, across=p[1], flat=0),
                                             size=at(x=0.9, across=p[0], flat=em.inf)),
                             medium=em.Medium(permittivity=p[2]))
        return em.Simulation(
            size=at(x=2.4, across=1.8, flat=0), run_time=3e-13, shutoff=1e-8, structures=[guide, block],
            grid_spec=em.GridSpec.uniform(dl=0.05), boundary_spec=em.BoundarySpec(**sides),
            sources=[em.ModeSource(center=(-0.8, 0, 0), size=plane, direction="+", mode_index=polarization,
                                   mode_spec=spec, source_time=em.GaussianPulse(freq0=F0, fwidth=3e13))],
            monitors=[em.ModeMonitor(center=(0.8, 0, 0), size=plane, freqs=[F0], mode_spec=spec, name="out",
                                     conjugated_dot_product=conjugated)])

    _against_differences(design, [0.23, 0.38, 5.0], lambda data: float(np.sum(np.abs(
        data["out"].amps.values) ** 2 * [[[1.0]], [[30.0]]])), near=3e-3)


@pytest.mark.parametrize("way", "+-")
def test_the_modes_of_a_guide_at_an_angle(way):
    """What passes a block beside a guide that crosses the planes at an angle, and what comes back:
    the modes of the two directions have profiles of their own there."""
    angle = 0.3
    layer, slope = em.Boundary.pml(num_layers=10), np.tan(angle)
    spec = em.ModeSpec(num_modes=1, angle_theta=angle, angle_phi=np.pi / 2)
    corners = [(-3.0, -3.0 * slope - 0.2), (3.0, 3.0 * slope - 0.2), (3.0, 3.0 * slope + 0.2),
               (-3.0, -3.0 * slope + 0.2)]

    def plane(x):
        return dict(center=(x, 0, x * slope), size=(0, em.inf, 1.3))

    def design(p):
        guide = em.Structure(geometry=em.PolySlab(vertices=corners, axis=1, slab_bounds=(-1, 1)),
                             medium=em.Medium(permittivity=6.0))
        block = em.Structure(geometry=em.Box(center=(0.2, 0, p[1]), size=(0.3, em.inf, p[0])),
                             medium=em.Medium(permittivity=p[2]))
        return em.Simulation(
            size=(2.8, 0, 2.4), run_time=3e-13, shutoff=1e-8, structures=[guide, block],
            grid_spec=em.GridSpec.uniform(dl=0.05),
            boundary_spec=em.BoundarySpec(x=layer, y=em.Boundary.periodic(), z=layer),
            sources=[em.ModeSource(direction="+", mode_index=0, mode_spec=spec, **plane(-1.0),
                                   source_time=em.GaussianPulse(freq0=F0, fwidth=3e13))],
            monitors=[em.ModeMonitor(freqs=[F0], mode_spec=spec, name=name, **plane(x))
                      for name, x in (("back", -0.5), ("out", 0.9))])

    def objective(data):
        out, back = (np.abs(data[name].amps.sel(direction=sign).values) ** 2
                     for name, sign in (("out", "+"), ("back", "-")))
        return float(np.sum(out) if way == "+" else 1e3 * np.sum(back))

    _against_differences(design, [0.23, 0.53, 6.0], objective, near=3e-3)


def test_every_value_of_a_medium_that_varies_in_space():
    """The derivative with respect to the permittivity at each position of the data, held against
    runs with a random change of all of them."""
    rng = np.random.default_rng(5)
    x, y = np.linspace(-0.3, 0.3, 7), np.linspace(-0.25, 0.25, 6)
    start, change = 2.0 + 2.0 * rng.random((7, 6, 1)), rng.random((7, 6, 1))

    def design(eps, method):
        block = em.Structure(geometry=em.Box(size=(0.6, 0.5, 0.3)), medium=em.CustomMedium(
            permittivity=em.SpatialDataArray(eps, coords=dict(x=x, y=y, z=[0.0])),
            interp_method=method))
        return _block((0.4, 0.0, 2.0), structures=[block], subpixel=False)

    for method in ("linear", "nearest"):
        sim = design(start, method)
        found = gradient.sensitivity(sim, _power)
        got = float(np.sum(found.pixels(sim.structures[0]) * change))
        ends = [_power(gradient._run(design(start + sign * 1e-3 * change, method))) for sign in (1, -1)]
        want = (ends[0] - ends[1]) / 2e-3
        print("adjoint", got, "difference", want)
        assert got == pytest.approx(want, rel=2e-3)


def _against_differences(design, params, objective, step=5e-4, near=2e-3, **kw):
    """The gradient along one direction that mixes all the parameters, held against the difference
    of two whole runs. The permittivity is differentiated over the same distance."""
    params = np.asarray(params, dtype=float)
    steps = np.broadcast_to(step, params.shape)
    value, slope = gradient.value_and_gradient(design, params, objective, step=step, **kw)
    # every parameter counts the same in the sum, whatever its sign and size
    way = steps * np.sign(slope) * np.linspace(1.0, 0.6, params.size)
    pinned = em.GridSpec.from_grid(design(params).grid)
    ports, far = kw.get("ports"), kw.get("far_fields", ())
    ends = []
    for sign in (1, -1):
        sim = design(params + sign * way).updated_copy(grid_spec=pinned)
        sims = {None: sim} if ports is None else ports.simulations(sim)
        data = {name: gradient._own(gradient._run(one), far) for name, one in sims.items()}
        ends.append(float(objective(data[None] if ports is None else ports.collect(data))))
    want = (ends[0] - ends[1]) / 2
    print("value", value, "adjoint", slope, "along the way", float(slope @ way), "difference", want)
    assert float(slope @ way) == pytest.approx(want, rel=near)
    return value, slope


COARSE = dict(grid_spec=em.GridSpec.uniform(dl=0.1),
              boundary_spec=em.BoundarySpec.all_sides(em.PML(num_layers=8)))


def test_fluxes_and_fields_on_planes_and_in_volumes():
    """Every kind of flux and field monitor in one objective: a plane along each axis, a closed box
    without one of its faces, and E and H on a plane, on a line and in a volume."""
    f = [F0, 2.1e14]
    monitors = [
        em.FluxMonitor(center=(0.55, 0, 0), size=(0, 0.8, 0.9), freqs=f, name="x"),
        em.FluxMonitor(center=(0, 0.45, 0.1), size=(0.7, 0, 0.6), freqs=f, normal_dir="-", name="y"),
        em.FluxMonitor(center=(0, 0.1, 0.45), size=(em.inf, em.inf, 0), freqs=f, name="z"),
        em.FluxMonitor(center=(-0.55, 0, 0), size=(0.3, 0.5, 0.5), freqs=f, name="box",
                       exclude_surfaces=("z-",)),
        em.FieldMonitor(center=(0.55, 0.1, 0.07), size=(0, 0.4, 0.3), freqs=f, name="plane"),
        em.FieldMonitor(center=(0.45, 0.1, 0.05), size=(0.2, 0.2, 0.2), freqs=[F0], colocate=False,
                        fields=["Ex", "Hz"], name="volume"),
        em.FieldMonitor(center=(0.5, 0.2, 0.05), size=(0, 0.5, 0), freqs=[F0], fields=["Hy"],
                        name="line")]

    def objective(data):
        out = sum(k * float(data[name].flux.values @ [1.0, -0.4])
                  for k, name in enumerate(("x", "y", "z", "box"), 1))
        plane = data["plane"]
        for scale, names in ((1e-6, ("Ex", "Ey", "Ez")), (0.1, ("Hx", "Hy", "Hz"))):
            out += scale * sum(float(np.sum(np.abs(getattr(plane, c).values) ** 2)) for c in names)
        # the slope of an imaginary part alone makes currents without a real part
        out += float(np.sum(data["volume"].Ex.values).imag) * 1e-2
        out += float(np.sum(data["volume"].Hz.values).real) + float(np.sum(data["line"].Hy.values).imag)
        return out

    _against_differences(lambda p: _block(p, monitors=monitors, **COARSE), [0.37, 0.04, 3.0], objective)


def _grating(p, angle=0.0, around=0.0, turn=0.0, normal=2):
    """A bar and a post in every period of a cell whose light comes from below, along ``normal``.
    The parameters are the width, the height and the permittivity of the bar."""
    width, height, eps = p
    periods = (1.7, 1.1)

    def place(v):                            # from the frame in which the light comes along z
        return {2: tuple(v), 0: (v[2], v[0], v[1]), 1: (v[1], v[2], v[0])}[normal]

    lossy = dict(conductivity=2e-2)          # so that what the grating keeps dies away
    source = em.PlaneWave(center=place((0, 0, -0.6)), size=place((em.inf, em.inf, 0)), direction="+",
                          angle_theta=angle, angle_phi=around, pol_angle=turn,
                          source_time=em.GaussianPulse(freq0=F0, fwidth=2e13))
    sides = {}
    for d in (0, 1):
        axis = place((0, 1, 2)).index(d)
        sides["xyz"[axis]] = (em.Boundary.bloch_from_source(source, periods[d], axis) if angle
                              else em.Boundary.periodic())
    ends = em.Absorber(num_layers=40)
    sides["xyz"[normal]] = em.Boundary(minus=ends, plus=ends)
    plane = dict(size=place((em.inf, em.inf, 0)), freqs=[F0, 1.03 * F0])
    return em.Simulation(
        size=place((*periods, 2.0)), run_time=4e-13, shutoff=1e-9, sources=[source],
        grid_spec=em.GridSpec.uniform(dl=0.1), boundary_spec=em.BoundarySpec(**sides),
        structures=[em.Structure(geometry=em.Box(center=place(center), size=place(size)),
                                 medium=em.Medium(permittivity=value, **lossy)) for center, size, value in (
            ((0.1, 0, 0), (width, 0.5, height), eps), ((-0.5, 0.2, 0.05), (0.3, 0.6, 0.2), 3.0))],
        monitors=[em.DiffractionMonitor(center=place((0, 0, 0.75)), **plane, name="over"),
                  em.DiffractionMonitor(center=place((0, 0, -0.85)), **plane, normal_dir="-", name="back")])


def _orders(data):
    """Powers and amplitudes of the orders on both sides."""
    out = 0.0
    for k, name in enumerate(("over", "back"), 1):
        power, amps = data[name].power, data[name].amps
        long = "orders_x" if power.sizes["orders_x"] >= power.sizes["orders_y"] else "orders_y"
        other = {"orders_x": "orders_y", "orders_y": "orders_x"}[long]
        a = [amps.sel({long: m, other: 0}).isel(f=n) for n, m in enumerate((0, -1))]
        out += k * float(power.sel({long: 0, other: 0}).values @ [1.0, 0.5])
        out += float((a[0].sel(polarization="p").item() * np.exp(0.4j)).real)
        out += float((a[1].sel(polarization="s").item() * np.exp(1.1j)).imag)
    return out


@pytest.mark.parametrize("light", [
    dict(turn=np.pi / 2), dict(angle=0.35, around=0.5, turn=0.6), dict(angle=0.35, turn=0.6, normal=0)])
def test_the_orders_of_a_grating(light):
    """Light along the normal and at an angle, where the fields of the run are complex."""
    _against_differences(lambda p: _grating(p, **light), [0.62, 0.33, 3.5], _orders)


@pytest.mark.parametrize("light", [dict(turn=np.pi / 2), dict(angle=0.35, around=0.5, turn=0.6)])
def test_the_fields_of_a_whole_period(light):
    """A monitor over the whole cell of a grating: at the two ends of a period the fields are
    interpolated with those of the next one, which have a phase when the light comes at an angle."""
    whole = em.FieldMonitor(center=(0, 0, 0.35), size=(em.inf, em.inf, 0.3), freqs=[F0], name="cell",
                            fields=["Ex", "Hy"])
    weight = np.random.default_rng(7).normal(size=(2, 2, 18, 12, 6, 1))

    def objective(data):
        out = 0.0
        for w, name, scale in zip(weight[0] + 1j * weight[1], ("Ex", "Hy"), (1e-2, 3.0)):
            values = getattr(data["cell"], name).values
            w = w[tuple(slice(n) for n in values.shape)]
            assert w.shape == values.shape
            # the ends count most
            ends = np.ones(values.shape)
            ends[[0, -1]] = 5.0
            ends[:, [0, -1]] *= 5.0
            out += scale * float(np.sum(w * ends * values).real)
        return out

    _against_differences(lambda p: _grating(p, **light).updated_copy(monitors=[whole]),
                         [0.62, 0.33, 3.5], objective)


@pytest.mark.parametrize("symmetry", [(0, 0, 0), (0, 1, -1)])
def test_several_sources_frequencies_and_symmetry_planes(symmetry):
    """Nine frequencies, whose pulses share a few runs, in one flux; two sources; planes of
    symmetry, which the run backwards does without."""
    f = np.linspace(1.8e14, 2.2e14, 9)

    def design(p):
        pulse = em.GaussianPulse(freq0=2.05e14, fwidth=4e13, phase=0.7, amplitude=0.6)
        return _block((p[0], 0.0, p[1]), symmetry=symmetry, **COARSE, monitors=[
            em.FluxMonitor(center=(0.55, 0, 0), size=(0, 0.8, 0.8), freqs=f, name="through")],
            sources=[em.PointDipole(center=(x, 0, 0), polarization="Ez", source_time=time)
                     for x, time in ((-0.6, em.GaussianPulse(freq0=F0, fwidth=4e13)), (0.4, pulse))])

    _against_differences(design, [0.37, 3.0],
                         lambda data: float(data["through"].flux.values @ np.linspace(1, 2, 9)))


def test_a_structure_drawn_on_one_side_of_a_plane_of_symmetry():
    """It moves its image with it: the derivatives are those of the same structures with both halves
    drawn by hand, and what is drawn on the lower side alone has none."""
    def design(p, by_hand):
        glass, sides = em.Medium(permittivity=p[3]), (1, -1) if by_hand else (1,)
        shapes = [em.Structure(geometry=em.Cylinder(
            center=(-0.2, 0.27 * s, 0), radius=p[0], length=0.3, axis=2), medium=glass) for s in sides]
        shapes += [em.Structure(geometry=em.PolySlab(
            vertices=[(0.05, 0.12 * s), (0.4, 0.1 * s), (0.35, p[1] * s), (0.1, 0.4 * s)], axis=2,
            slab_bounds=(-0.15, 0.15)), medium=glass) for s in sides]
        bottom = -p[2] if by_hand else -0.05           # of a block across the plane
        across = em.Box.from_bounds((-0.45, bottom, 0.2), (0.1, p[2], 0.35))
        shapes.append(em.Structure(geometry=across, medium=glass))
        return _block((0.4, 0.0, 2.0), **COARSE, symmetry=(0, 1, 0), structures=shapes)

    start = np.array([0.13, 0.37, 0.24, 3.0])
    (value, half), (same, whole) = (
        _against_differences(lambda p: design(p, by_hand), start, _power, step=2e-3, near=1e-2)
        for by_hand in (False, True))
    assert value == pytest.approx(same, rel=1e-9)
    assert half == pytest.approx(whole, rel=1e-6)


def test_uniform_cells_that_reach_beyond_the_domain():
    """Fifteen cells along y under a plane of symmetry: counted from the plane, the last one on either
    side ends half a cell outside the domain. The value is that of the run, and the run backwards,
    which has no symmetry, is on the same cells."""
    def design(p):
        return _block((p[0], 0.0, p[1]), size=(1.6, 1.5, 1.4), symmetry=(0, 1, 0), **COARSE,
                      sources=[em.PointDipole(center=(-0.6, 0, 0.01), polarization="Ez",
                                              source_time=em.GaussianPulse(freq0=F0, fwidth=4e13))])

    start = np.array([0.37, 3.0])
    assert design(start).grid.boundaries.y[-9] == pytest.approx(0.8)
    value, slope = gradient.value_and_gradient(design, start, _power)
    assert value == pytest.approx(_power(gradient._run(design(start))), rel=1e-9)
    way = np.array([5e-4, 5e-3])
    ends = [_power(gradient._run(design(start + sign * way))) for sign in (1, -1)]
    assert float(slope @ way) == pytest.approx((ends[0] - ends[1]) / 2, rel=5e-4)


def test_shapes_and_media():
    """A cylinder, a sphere, a polygon with slanted walls and a box, one of a dispersive and one of
    an anisotropic medium: sizes, positions, vertices, permittivities, conductivity and poles.
    None comes within two cells of the absorbing layers, which would then hold it too: their
    strength follows the mean permittivity inside them, and that is not differentiated."""
    def design(p):
        eps, metal, sphere = em.Medium(permittivity=3.0), em.Drude(
            eps_inf=p[0], coeffs=[(p[1] * 1e14, 2e13)]), em.Lorentz(eps_inf=2.0, coeffs=[(p[2], 4e14, 1e13)])
        crystal = em.AnisotropicMedium(
            xx=eps, yy=em.Medium(permittivity=p[3], conductivity=0.01 * p[4]), zz=eps)
        shapes = [
            (em.Cylinder(center=(-0.2, p[5], 0.01), radius=p[6], length=0.4, axis=2), eps),
            (em.Sphere(center=(0.1, 0.15, p[7]), radius=0.2), sphere),
            (em.PolySlab(vertices=[(0.0, -0.4), (0.33, -0.35 + p[8]), (0.3, 0.0), (0.05, -0.05)], axis=2,
                         slab_bounds=(-0.21, 0.13), sidewall_angle=p[9]), crystal),
            (em.Box(center=(-0.2, 0.05, 0.2), size=(0.3, p[10], 0.2)), metal)]
        return _block((0.4, 0.0, 2.0), **COARSE,
                      structures=[em.Structure(geometry=g, medium=m) for g, m in shapes])

    start = [2.0, 1.5, 2.0, 2.5, 1.0, -0.3, 0.17, 0.05, 0.02, 0.1, 0.35]
    # the averaging samples curved surfaces, which shows in differences over less than this
    _against_differences(design, start, _power, step=3e-3, near=1e-2)


def test_the_conductivity_of_every_sample():
    """The derivative with respect to the conductivity, of each sample and at each position of the
    data of a medium that varies in space, against runs with a random change of all of them."""
    rng = np.random.default_rng(6)
    x, y = np.linspace(-0.3, 0.3, 7), np.linspace(-0.25, 0.25, 6)
    eps, start, change = (low + wide * rng.random((7, 6, 1)) for low, wide in (
        (2.0, 1.0), (0.005, 0.01), (0.0, 0.01)))

    def design(sigma):
        own = dict(x=x, y=y, z=[0.0])
        block = em.Structure(geometry=em.Box(size=(0.6, 0.5, 0.3)), medium=em.CustomMedium(
            permittivity=em.SpatialDataArray(eps, coords=own),
            conductivity=em.SpatialDataArray(sigma, coords=own)))
        return _block((0.4, 0.0, 2.0), structures=[block], subpixel=False, **COARSE)

    sim = design(start)
    found = gradient.sensitivity(sim, _power)
    got = float(np.sum(found.pixels(sim.structures[0], "conductivity") * change))
    ends = [_power(gradient._run(design(start + sign * 0.02 * change))) for sign in (1, -1)]
    assert got == pytest.approx((ends[0] - ends[1]) / 0.04, rel=2e-3)

    # the same block with one conductivity, as a sum over its samples
    def even(sigma):
        return _block((0.4, 0.0, 2.0), **COARSE, subpixel=False, structures=[em.Structure(
            geometry=em.Box(size=(0.6, 0.5, 0.3)), medium=em.Medium(permittivity=2.0, conductivity=sigma))])

    found = gradient.sensitivity(even(0.01), _power)
    inside = 0.0
    for name, per_sample in found.per_sample("conductivity").items():
        at = np.meshgrid(*(p / 1e-6 for p in gradient.pullback.places(found.grid, name)), indexing="ij")
        inside += float(per_sample[em.Box(size=(0.6, 0.5, 0.3)).inside(*at)].sum())
    _, slope = gradient.value_and_gradient(lambda p: even(p[0]), [0.01], _power)
    assert inside == pytest.approx(slope[0], rel=1e-6)
    with pytest.raises(ValueError, match="'permittivity' or 'conductivity'"):
        found.per_sample("index")


@pytest.mark.parametrize("shape, start, asks", [
    (lambda p: em.Box(center=(p[1], 0.04, 0.02), size=(p[0], p[2], 0.33)), [0.4, 0.053, 0.37], {}),
    (lambda p: em.Box(center=(p[1], 0.04, 0.02), size=(p[0], p[2], 0.33)), [0.4, 0.053, 0.37],
     {"corners": True}),
    (lambda p: em.Cylinder(center=(p[1], 0.04, 0.02), radius=p[0], length=p[2]), [0.21, 0.013, 0.33], {}),
    (lambda p: em.Cylinder(center=(p[1], 0.04, 0.02), radius=p[0], length=p[2]), [0.21, 0.013, 0.33],
     {"dispersive": True})])
def test_a_perfect_conductor_that_moves(shape, start, asks):
    """With the conformal treatment the grid follows its surface continuously. No face lies close to
    a grid line, where the least part of a cell that a stable time step allows makes a bend. The
    runs know the place of a surface to 1/4096 of a cell, so the difference is one over percents. With the
    field at the edges of the box its factors move with them. The body beside the conductor touches it."""
    beside = em.Medium(permittivity=2.5)
    if asks.get("dispersive"):
        beside, asks = em.Lorentz(eps_inf=2.0, coeffs=[(0.5, 4e14, 1e13)]), {}

    def design(p):
        return _block((0.4, 0.0, 2.0), attrs={"openem": {"conformal": True, **asks}}, **COARSE, structures=[
            em.Structure(geometry=em.Box(center=(0.1, 0.3, 0), size=(0.5, 0.2, 0.4)),
                         medium=beside),
            em.Structure(geometry=shape(p), medium=em.PEC)])

    _against_differences(design, start, _power, step=2e-3, near=1e-2)


@pytest.mark.skipif(not hasattr(em, "FullyAnisotropicMedium"), reason="no medium with a full tensor")
def test_a_medium_with_a_permittivity_tensor():
    """At its surface the update has no exact transpose, so this holds to about a percent."""
    def design(p, place=0.03, twist=0.0, **changed):
        eps = np.diag(p[:3])
        eps[0, 1] = eps[1, 0] = p[3]
        eps[0, 2] = eps[2, 0] = p[4]
        sigma = twist * np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        medium = em.FullyAnisotropicMedium(permittivity=eps, conductivity=sigma)
        return _block((0.4, 0.0, 2.0), **changed, structures=[em.Structure(
            geometry=em.Box(center=(place, 0.04, 0.02), size=(0.45, 0.42, 0.33)), medium=medium)])

    start = np.array([3.0, 2.6, 3.4, 0.5, 0.4])
    _against_differences(design, start, _power, step=1e-2, near=2e-2)
    for wrong, at, what in ((lambda p: design(start, place=p[0]), 0.03, "shape of a structure"),
                            (lambda p: design(start, twist=p[0]), 0.005, "antisymmetric part"),
                            (lambda p: design([*p, *start[1:]], place=-0.4), 3.0, "lies in or beside")):
        with pytest.raises(NotImplementedError, match=what):
            gradient.value_and_gradient(wrong, [at], _power)


def _line(p, monitors=()):
    """Two strips one over the other with a block between them, and a port at either end. The
    parameters are the length (mm), the place across the strips and the permittivity of the block."""
    mm = 1e3
    length, place, eps = p
    strips = [em.Structure(geometry=em.Box(center=(0, 0, z * mm), size=(12 * mm, 3 * mm, 0)), medium=em.PEC)
              for z in (0, 2)]
    block = em.Structure(medium=em.Medium(permittivity=eps), geometry=em.Box(
        center=(0, place * mm, 1 * mm), size=(length * mm, 3.1 * mm, 1.2 * mm)))
    return em.Simulation(
        size=(18 * mm, 10 * mm, 10 * mm), center=(0, 0, 1 * mm), run_time=6e-9, shutoff=1e-9,
        grid_spec=em.GridSpec.uniform(dl=1 * mm), structures=[block, *strips], monitors=monitors,
        boundary_spec=em.BoundarySpec.all_sides(em.PML(num_layers=8)))


PORTS = [rf.LumpedPort(name=name, center=(x * 1e3, 0, 1e3), size=(0, 2e3, 2e3), voltage_axis=2, impedance=r)
         for name, x, r in (("a", -5.0, 50.0), ("b", 5.0, 75.0))]


def test_what_ports_and_a_far_field_give():
    record, faces = farfield.box("far", [10e9], (-7e3, -4e3, -2e3), (7e3, 4e3, 4e3))

    def objective(ports):
        far = ports.sim_data["a"]["far"]
        return (abs(ports.s_param("b", "a")[1]) ** 2 + 0.01 * ports.z_in("b")[0].imag
                + 1e-3 * ports.z_matrix()[1, 1, 0].imag + 20 * abs(ports.i["a"][1, 1])
                + float(far.directivity.values[7, 12, 0])
                + float(far.radiated_power.values[0]) / ports.power_accepted("a")[1]
                + 10 * (far.Etheta.values[20, 30, 0] * np.exp(0.3j)).real)

    _against_differences(lambda p: _line(p, faces), [5.2, 0.13, 3.0], objective, step=2e-3, near=5e-3,
                         ports=gradient.Ports(PORTS, [9e9, 10e9, 11e9]), far_fields=[record])


def test_ports_that_are_driven_together():
    def objective(active):
        return abs(active.active_reflection("b")[1]) ** 2 + 1e-2 * active.active_impedance("a")[0].real

    _against_differences(_line, [5.2, 0.13, 3.0], objective, step=2e-3, near=5e-3, ports=gradient.Ports(
        PORTS, [9e9, 10e9, 11e9], together=True, delays={"b": 2e-11}))


def test_an_objective_of_many_numbers():
    """More numbers than can be changed one by one: with autograd, with a derivative written by
    hand, and refused when the objective offers neither, or a wrong one."""
    autograd = pytest.importorskip("autograd")
    import autograd.numpy as anp

    def design(p):
        return _block((p[0], 0.04, p[1]), monitors=[
            em.FieldMonitor(size=(1.4, 1.2, 0.3), freqs=[F0], fields=["Ex", "Ez"], name="all"),
            em.FluxMonitor(center=(0.55, 0, 0), size=(0, 0.8, 0.8), freqs=[F0], name="through")], **COARSE)

    def objective(data):
        e = data["all"]
        return (1e-6 * anp.sum(anp.abs(e.Ez.sel(f=F0).values) ** 2) + data["through"].flux.values[0]
                + 1e-3 * anp.sum(anp.real(e.Ex.isel(x=slice(2, 9)).values * anp.exp(0.3j))))

    def by_hand(data, factor=1.0):
        ex = np.zeros(data["all"].Ex.shape, dtype=complex)
        ex[2:9] = 1e-3 * np.exp(-0.3j)
        return {("all", "Ez"): factor * 2e-6 * data["all"].Ez.values, ("all", "Ex"): ex,
                ("through", "flux"): np.ones(1)}

    assert autograd and gradient.MANY == 4000
    params = [0.37, 3.0]
    old, gradient.MANY = gradient.MANY, 100
    try:
        _, slope = _against_differences(design, params, objective)
        _, other = gradient.value_and_gradient(design, params, objective, slopes=by_hand, step=5e-4)
        np.testing.assert_allclose(other, slope, rtol=1e-6)
        with pytest.raises(ValueError, match="not that of its values"):
            gradient.value_and_gradient(design, params, objective, slopes=lambda d: by_hand(d, 1.1))
        with pytest.raises(NotImplementedError, match="autograd.numpy"):
            gradient.value_and_gradient(design, params, lambda d: float(np.sum(np.abs(d["all"].Ez) ** 2)))
    finally:
        gradient.MANY = old


def test_the_read_outs_run_backwards():
    """The far field is linear in the fields on the faces: what goes back through it has the same
    product with a change of the fields as what comes out has with the change of the result."""
    rng = np.random.default_rng(3)
    walls = [(2, -1, "pec"), (0, 1, "pmc")]
    record, monitors = farfield.box("far", [F0], (-0.5, -0.4, 0), (0, 0.4, 0.7), origin=(0, 0, 0),
                                    walls=walls)
    assert len(monitors) == 4
    around = em.Simulation(size=(2, 2, 2), run_time=1e-13, medium=em.Medium(permittivity=2.25),
                           grid_spec=em.GridSpec.uniform(0.1))

    def fields():
        out = []
        for m in monitors:
            at = [np.linspace(c - s / 2, c + s / 2, 7 + a) if s else np.array([c])
                  for a, (c, s) in enumerate(zip(m.center, m.size))]
            shape = (*(x.size for x in at), 1)
            out.append(em.FieldData(monitor=m, **{name: em.ScalarFieldDataArray(
                rng.normal(size=shape) + 1j * rng.normal(size=shape), coords=dict(zip("xyzf", (*at, [F0]))))
                for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")}))
        return em.SimulationData(simulation=around, data=tuple(out))

    base, change = fields(), fields()

    def pattern(t):
        moved = [dataclasses.replace(a, **{n: getattr(a, n) + t * getattr(b, n) for n in ("Ex", "Ey", "Ez",
                 "Hx", "Hy", "Hz")}) for a, b in zip(base.data, change.data)]
        return farfield.pattern_data(dataclasses.replace(base, data=tuple(moved)), record, 15.0)

    here, ends = pattern(0.0), [pattern(1e-5), pattern(-1e-5)]
    slopes = {name: rng.normal(size=getattr(here, name).shape) + (
        1j * rng.normal(size=getattr(here, name).shape) if name[0] == "E" else 0.0)
        for name in ("Etheta", "Ephi", "directivity", "radiated_power")}
    want = sum(float(np.sum(np.conj(w) * (getattr(ends[0], n) - getattr(ends[1], n)).values).real)
               for n, w in slopes.items()) / 2e-5
    back = farfield.slopes_of_faces(base, record, slopes, 15.0)
    got = sum(float(np.sum(np.conj(w) * getattr(change[monitor], name).values).real)
              for (monitor, name), w in back.items())
    assert got == pytest.approx(want, rel=1e-6)


def test_what_is_not_covered_is_refused():
    """A domain that changes, a conductor that moves, a recorded time signal, an apodized monitor."""
    params = (0.37, 0.04, 3.0)

    def metal(p):
        rod = em.Structure(geometry=em.Box(size=(p[0], 0.2, 0.2)), medium=em.PEC)
        return _block(params, structures=[rod])

    signal = em.FieldTimeMonitor(center=(0.55, 0, 0), size=(0, 0, 0), fields=["Ez"], name="signal",
                                 interval=200)
    kerr = em.Medium(permittivity=2.0, nonlinear_spec=em.NonlinearSpec(
        models=[em.NonlinearSusceptibility(chi3=1e-3)])) if hasattr(em, "NonlinearSpec") else None
    apodized = em.FieldMonitor(center=(0.55, 0, 0), size=(0, 0, 0), freqs=[F0], fields=["Ez"], name="there",
                               apodization=em.ApodizationSpec(start=2e-14, width=5e-15))
    with pytest.raises(NotImplementedError, match="size of the simulation changes"):
        gradient.value_and_gradient(lambda p: _block(params, size=(1.6 + p[0], 1.4, 1.4)), [0.1], _power)
    with pytest.raises(NotImplementedError, match="perfect conductor"):
        gradient.value_and_gradient(metal, [0.3], _power)
    with pytest.raises(NotImplementedError, match="thinner than a cell|conformal"):
        gradient.value_and_gradient(lambda p: _block(
            params, attrs={"openem": {"conformal": True}}, structures=[
                em.Structure(geometry=em.Box(size=(p[0], 0.3, 0)), medium=em.PEC)]), [0.3], _power)
    with pytest.raises(NotImplementedError, match="clipped"):
        gradient.value_and_gradient(lambda p: _block(params, structures=[em.Structure(
            medium=em.Medium(permittivity=2.0), geometry=em.ClipOperation(
                operation="difference", geometry_a=em.Box(size=(0.3, 0.3, 0.3)),
                geometry_b=em.Sphere(radius=p[0])))]), [0.1], _power)
    with pytest.raises(NotImplementedError, match="magnetic conductor"):
        gradient.value_and_gradient(lambda p: _block(params, structures=[
            em.Structure(geometry=em.Box(size=(p[0], 0.2, 0.2)), medium=em.PMC)]), [0.3], _power)
    if kerr is not None:
        with pytest.raises(NotImplementedError, match="nonlinear"):
            gradient.sensitivity(_block(params, structures=[em.Structure(
                geometry=em.Box(size=(0.3, 0.3, 0.3)), medium=kerr)]), _power)
    with pytest.raises(NotImplementedError, match="FieldTimeData"):
        gradient.value_and_gradient(lambda p: _block(p, monitors=[
            signal, em.FluxMonitor(center=(0.55, 0, 0), size=(0, 0.5, 0.5), freqs=[F0], name="f")], **COARSE),
            params, lambda data: float(np.max(data["signal"].Ez.values)))
    with pytest.raises(NotImplementedError, match="apodization"):
        gradient.value_and_gradient(lambda p: _block(p, monitors=[apodized], **COARSE), params,
                                    lambda data: float(abs(data["there"].Ez.values.item())))


def test_a_parameter_that_moves_nothing_has_no_slope():
    value, slope = gradient.value_and_gradient(lambda p: _block((0.37, 0.04, 3.0), shutoff=1e-3),
                                               [1.0, 2.0], _power)
    assert value > 0 and np.array_equal(slope, np.zeros(2))
