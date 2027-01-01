# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The gradients that ``openem.install()`` and ``autograd`` give for a tidy3d simulation, against
central differences of OpenEM's own runs, for one design variable of every kind."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")
pytest.importorskip("autograd")

F0 = 2.0e14
PULSE = dict(freq0=F0, fwidth=2e13)
RISE = 0.3
BAND = [0.96 * F0, F0, 1.01 * F0, 1.04 * F0]

#: (variable, objective): the largest deviation, relative to the largest derivative
CASES = {
    ("hole", "mode"): 0.02, ("block", "flux"): 0.02, ("slanted", "plane"): 0.02, ("bounds", "mode"): 0.02,
    ("permittivity", "both"): 0.02, ("pixels", "volume"): 0.02, ("across", "mode"): 0.02,
    ("across", "plane"): 0.02, ("hole", "orders"): 0.02, ("hole", "period"): 0.02,
    ("half", "mode"): 0.02, ("halves", "mode"): 0.02, ("across", "modes"): 0.005, ("several", "runs"): 0.02,
    ("leaning", "out"): 0.02, ("leaning", "back"): 0.02, ("covered", "mode"): 0.02,
    ("halves", "side"): 0.02, ("half", "beside"): 0.02, ("hole", "between"): 0.02,
    ("permittivity", "between"): 0.005,
    ("guide", "point"): 0.005, ("near", "point"): 0.01, ("into", "point"): 0.01}


def _structures(kind, p):
    """The start values of the parameters without ``p``, and the structures with it."""
    import autograd.numpy as anp

    glass, air = td.Medium(permittivity=6.0, conductivity=0.005), td.Medium()
    strip = td.Structure(geometry=td.Box(size=(td.inf, 0.5, 0.3)), medium=glass)
    if kind in ("hole", "covered"):         # radius and place; "covered": metal inside the strip
        start = [0.17, 0.04, 0.03]
        made = p is not None and td.Structure(
            geometry=td.Cylinder(center=(p[1], p[2], 0), radius=p[0], length=0.3, axis=2), medium=air)
    elif kind == "block":                   # two sizes and a place
        start = [0.52, 0.31, 0.02]
        made = p is not None and td.Structure(
            geometry=td.Box(center=(p[2], 0.33, 0), size=(p[0], p[1], 0.3)), medium=glass)
    elif kind == "slanted":                 # vertices of a body with sloped walls
        start = [-0.31, 0.12, 0.33, 0.09, 0.27, 0.52, -0.22, 0.47]
        made = p is not None and td.Structure(geometry=td.PolySlab(
            vertices=anp.reshape(p, (-1, 2)), axis=2, slab_bounds=(-0.15, 0.15), sidewall_angle=0.15),
            medium=glass)
    elif kind == "bounds":                  # bottom and top
        start = [-0.14, 0.17]
        made = p is not None and td.Structure(geometry=td.PolySlab(
            vertices=[(-0.3, 0.1), (0.3, 0.1), (0.25, 0.55), (-0.2, 0.5)], axis=2, slab_bounds=(p[0], p[1])),
            medium=glass)
    elif kind == "permittivity":
        start = [4.0]
        made = p is not None and td.Structure(geometry=td.Box(center=(0, 0.35, 0), size=(0.6, 0.4, 0.3)),
                                              medium=td.Medium(permittivity=p[0]))
    elif kind == "pixels":
        start = (3 + 2 * np.random.default_rng(1).random(6)).tolist()
        x, y = np.linspace(-0.25, 0.25, 3), np.linspace(0.2, 0.5, 2)
        made = p is not None and td.Structure(
            geometry=td.Box(center=(0, 0.35, 0), size=(0.6, 0.4, 0.3)),
            medium=td.CustomMedium(permittivity=td.SpatialDataArray(
                anp.reshape(p, (3, 2, 1)), coords=dict(x=x, y=y, z=[0.0]))))
    elif kind in ("half", "halves"):        # beside the plane of symmetry: on one side of it, on both
        start = [0.11, 0.42, 0.31]
        sides = (1, -1) if kind == "halves" else (1,)
        made = p is not None and td.Structure(medium=td.Medium(permittivity=3.0), geometry=td.GeometryGroup(
            geometries=[g for s in sides for g in (
                td.Cylinder(center=(0.3, s * p[1], 0), radius=p[0], length=0.3, axis=2),
                td.Box(center=(-0.15, s * 0.4, 0), size=(p[2], 0.3, 0.3)))]))
    elif kind == "leaning":                 # beside a guide that rises along x (see _leaning)
        start = [0.23, 0.53, 6.0]
        strip = td.Structure(medium=td.Medium(permittivity=6.0), geometry=td.PolySlab(
            vertices=[(x, x * RISE + up) for x, up in ((-3, -0.2), (3, -0.2), (3, 0.2), (-3, 0.2))],
            axis=1, slab_bounds=(-0.25, 0.25)))
        made = p is not None and td.Structure(
            medium=td.Medium(permittivity=p[2]),
            geometry=td.Box(center=(0.2, 0, p[1]), size=(0.3, 0.5, p[0])))
    elif kind == "guide":                   # the strip itself, which runs through two absorbing layers
        start = [0.47, 0.33, 6.0]
        made = p is not None and td.Structure(geometry=td.Box(size=(td.inf, p[0], p[1])),
                                              medium=td.Medium(permittivity=p[2]))
    elif kind in ("near", "into"):          # ends before an absorbing layer, runs through it
        start = [0.42, 0.83 if kind == "near" else 0.57]
        made = p is not None and td.Structure(medium=glass, geometry=td.Box(
            center=(0.1, 0.5 * (p[1] + (0.45 if kind == "near" else 3.0)), 0),
            size=(p[0], p[1] - 0.45 if kind == "near" else 3.0 - p[1], 0.3)))
    else:                                   # "across": a block through the plane of symmetry
        start = [0.52, 0.81]
        made = p is not None and td.Structure(geometry=td.Box(size=(p[0], p[1], 0.3)), medium=glass)
    metal = td.Structure(geometry=td.Box(size=(0.7, 0.4, 0.2)), medium=td.PECMedium())
    if p is None:
        return start
    return [made] if kind == "guide" else [metal] * (kind == "covered") + [strip, made]


def _leaning(objective, p):
    """A guide that crosses the planes of its modes at an angle, where the modes of the two directions
    have profiles of their own; what passes the block, or what comes back from it."""
    spec = td.ModeSpec(num_modes=1, angle_theta=float(np.arctan(RISE)), angle_phi=np.pi / 2)

    def plane(x):
        return dict(center=(x, 0, x * RISE), size=(0, 1.1, 1.3), mode_spec=spec)

    return td.Simulation(
        size=(2.8, 1.2, 2.4), run_time=3e-13, shutoff=1e-8, grid_spec=td.GridSpec.uniform(dl=0.05),
        structures=_structures("leaning", p), symmetry=(0, -1, 0),
        boundary_spec=td.BoundarySpec.all_sides(td.PML(num_layers=10)),
        sources=[td.ModeSource(direction="+", mode_index=0, source_time=td.GaussianPulse(**PULSE),
                               **plane(-1.0))],
        monitors=[td.ModeMonitor(freqs=[F0], name="mode", **plane(0.9 if objective == "out" else -0.5))])


def _simulation(kind, objective, p):
    if kind == "leaning":
        return _leaning(objective, p)
    side = dict(center=(0.8, 0, 0), size=(0, 1.6, 1.4), freqs=[F0])
    if objective in ("orders", "period"):
        plane = dict(center=(0, 0, 0.8), size=(td.inf, td.inf, 0), freqs=[F0])
        bounds = td.BoundarySpec(x=td.Boundary.periodic(), y=td.Boundary.periodic(),
                                 z=td.Boundary.absorber(num_layers=60))
        return td.Simulation(
            size=(1.9, 1.3, 2.2), run_time=4e-13, shutoff=1e-8, grid_spec=td.GridSpec.uniform(dl=0.05),
            structures=_structures(kind, p), boundary_spec=bounds,
            sources=[td.PlaneWave(center=(0, 0, -0.7), size=(td.inf, td.inf, 0), direction="+",
                                  source_time=td.GaussianPulse(**PULSE))],
            monitors=[td.DiffractionMonitor(name="orders", **plane) if objective == "orders"
                      else td.FieldMonitor(name="field", fields=["Ex"], **plane)])
    monitors = dict(
        mode=td.ModeMonitor(mode_spec=td.ModeSpec(num_modes=1), name="mode", **side),
        modes=td.ModeMonitor(mode_spec=td.ModeSpec(num_modes=1), name="mode", **{**side, "freqs": BAND}),
        flux=td.FluxMonitor(name="flux", enable_adjoint=True, **side),
        between=td.ModeMonitor(mode_spec=td.ModeSpec(num_modes=1), name="mode",    # two grid lines
                               **{**side, "center": (0.825, 0, 0)}),
        side=td.ModeMonitor(mode_spec=td.ModeSpec(num_modes=1), name="mode",       # beside the plane
                            **{**side, "center": (0.8, 0.45, 0), "size": (0, 0.9, 1.4)}),
        beside=td.FieldMonitor(center=(0.8, 0.4, 0), size=(0, 0.4, 0.4), freqs=[F0], name="field"),
        plane=td.FieldMonitor(center=(0.8, 0, 0), size=(0, 0.6, 0.4), freqs=[F0], name="field"),
        volume=td.FieldMonitor(center=(0.7, 0.1, 0.0), size=(0.2, 0.33, 0.21), freqs=[F0], name="field",
                               colocate=False))
    monitors["point"] = td.FieldMonitor(center=(0.8, 0.03, 0.02), size=(0, 0, 0), freqs=[F0], name="field")
    used = [monitors["mode"], monitors["plane"]] if objective == "both" else [monitors[objective]]
    source = td.PointDipole(center=(-0.8, 0.02, 0), polarization="Ey", source_time=td.GaussianPulse(**PULSE))
    if objective != "point":
        source = td.ModeSource(center=(-0.8, 0, 0), size=(0, 1.6, 1.4), direction="+", mode_index=0,
                               mode_spec=td.ModeSpec(num_modes=1), source_time=td.GaussianPulse(**PULSE))
    return td.Simulation(
        size=(2.6, 1.9, 1.6), run_time=4e-13, shutoff=1e-8, grid_spec=td.GridSpec.uniform(dl=0.05),
        structures=_structures(kind, p),
        symmetry=(0, -1, 0) if kind in ("across", "half", "halves") else (0, 0, 0),
        boundary_spec=td.BoundarySpec.all_sides(td.PML()), monitors=used, sources=[source])


def _value(objective, data):
    import autograd.numpy as anp

    out = 0.0
    if objective in ("mode", "side", "both", "between"):
        out = out + anp.sum(anp.abs(data["mode"].amps.sel(direction="+").values) ** 2)
    if objective in ("out", "back"):
        way = "+" if objective == "out" else "-"
        out = out + anp.sum(anp.abs(data["mode"].amps.sel(direction=way).values) ** 2)
    if objective == "modes":
        amps = data["mode"].amps.sel(direction="+", mode_index=0).values
        out = out + anp.sum(anp.abs(amps) ** 2 * np.array([1.0, -0.5, 0.3, 0.8]))
    if objective == "flux":
        out = out + anp.sum(data["flux"].flux.values)
    if objective in ("plane", "volume", "beside", "both", "point"):
        for name, scale in (("Ey", 1e-3), ("Hz", 1e2)):
            out = out + scale * anp.sum(anp.abs(getattr(data["field"], name).values) ** 2)
    if objective == "period":                # against a constant field, so that the sum does change
        out = out + 1e-6 * anp.sum(anp.abs(data["field"].Ex.values + 25j) ** 2)
    if objective == "orders":
        power = data["orders"].power
        out = out + anp.sum(power.sel(orders_x=1, orders_y=0).values)
        out = out + 0.3 * anp.sum(power.sel(orders_x=0, orders_y=0).values)
    return out


def _measure():
    """All cases, in a process of its own: the hook replaces functions of tidy3d."""
    import autograd
    from tidy3d import web

    import openem

    openem.install()
    out = {}
    for kind, objective in CASES:
        def f(p):
            if kind != "several":
                data = web.run(_simulation(kind, objective, p), task_name="t", verbose=False)
                return _value(objective, data)
            data = web.run_async({"a": _simulation("block", "mode", p), "b": _simulation(
                "permittivity", "mode", 8.0 * p[:1])}, verbose=False)
            return _value("mode", data["a"]) + 0.5 * _value("mode", data["b"])

        p = np.array(_structures("block" if kind == "several" else kind, None))
        step = 1e-3 if kind == "leaning" else 2e-3
        gradient = autograd.grad(f)(p)
        which = range(p.size) if p.size < 4 else (0, 3, 5)
        differences = [(float(f(p + step * e)) - float(f(p - step * e))) / (2 * step)
                       for e in np.eye(p.size)[list(which)]]
        out[f"{kind} {objective}"] = [[float(gradient[i]) for i in which], differences]
    return out


@pytest.fixture(scope="module")
def measured():
    pytest.importorskip("cupy", reason="needs CUDA and cupy")
    env = dict(os.environ, OPENEM_SUBPIXEL="native", OPENEM_SHAPEGRAD="eps", OPENEM_EPS_CACHE="")
    done = subprocess.run([sys.executable, __file__], capture_output=True, text=True, env=env, timeout=900)
    lines = [text for text in done.stdout.splitlines() if text.startswith("RESULT ")]
    assert done.returncode == 0 and lines, done.stderr[-3000:]
    return json.loads(lines[0][len("RESULT "):])


@pytest.mark.parametrize("case", list(CASES), ids=" ".join)
def test_against_differences(measured, case):
    gradient, differences = (np.array(v) for v in measured[" ".join(case)])
    off = np.abs(gradient - differences).max() / np.abs(differences).max()
    print("ratio", gradient / differences, "largest deviation", off)
    assert off < CASES[case]


def test_a_structure_drawn_on_one_side_of_a_plane_of_symmetry(measured):
    """It moves its image with it, as when both are drawn."""
    half, whole = (np.array(measured[f"{kind} mode"][0]) for kind in ("half", "halves"))
    assert half == pytest.approx(whole, rel=1e-3)


@pytest.mark.parametrize("box", [
    ((-0.2, 0.4, -0.3), (0.4, 3.5, 0.3)), ((-3.0, -0.4, -0.3), (3.0, 0.4, 0.3)),
    ((-3.0, -3.0, -3.0), (-0.9, -0.7, -0.6)), ((-0.4, 0.4, -0.2), (0.2, 0.8, 0.2))])
@pytest.mark.parametrize("kind", ["guide", "near", "into"])
def test_the_part_of_a_simulation_near_an_absorbing_layer(monkeypatch, kind, box):
    """It has the permittivity that the whole has there, through the layer as well."""
    from openem.nb import shapegrad
    from openem.scene import media, subpixel

    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    sim = _simulation(kind, "point", _structures(kind, None)).updated_copy(monitors=())
    ends = [np.asarray(getattr(sim.grid.boundaries, a), float)[[0, -1]] for a in "xyz"]
    lo, hi = (np.array([float(np.clip(v, *e)) for v, e in zip(corner, ends)]) for corner in box)
    with subpixel.local_subpixel(True):
        part = shapegrad._window(sim, lo, hi)
        assert part.grid.num_cells != sim.grid.num_cells
        for name in ("Ex", "Ey", "Ez"):
            maps = [media.epsilon_in_box(one, td.Box.from_bounds(tuple(lo), tuple(hi)), name, F0)
                    for one in (sim, part)]
            assert all(np.allclose(a, b, atol=1e-9) for a, b in zip(maps[0][1], maps[1][1]))
            assert np.array_equal(maps[0][0], maps[1][0])


def test_the_fields_of_a_body_that_an_absorbing_layer_continues(monkeypatch):
    """They are kept through the whole layer, and where no layer is near as the client asks for them."""
    from openem.nb import shapegrad

    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    sim = _simulation("near", "point", _structures("near", None))
    asked = [td.FieldMonitor(center=(0.1, y, 0), size=(0.6, 0.4, 0.5), freqs=[F0], name="a")
             for y in (0.0, 0.7)]
    kept = shapegrad._through_layers(sim, asked)
    assert kept[0] is asked[0]
    lo, hi = (np.array(b) for b in kept[1].geometry.bounds)
    assert lo == pytest.approx([-0.2, 0.5, -0.25])
    assert hi == pytest.approx([0.4, float(sim.grid.boundaries.y[-1]), 0.25])


@pytest.mark.parametrize("size, centre, said", [
    ((0.4, 0.3, 0.3), (0, 0, 0), False), ((td.inf, 0.3, 0.3), (0, 0, 0), True),
    ((0.4, 0.2, 0.3), (0, 0.74, 0), False), ((0.4, 0.2, 0.3), (0, 0.76, 0), True),
    ((0.4, 0.2, 0.3), (0, -0.76, 0), True), ((0.4, 0.2, 0.9), (0, 0, 0.5), False)])
def test_which_bodies_reach_an_absorbing_layer(monkeypatch, size, centre, said):
    """From two cells before the layer on; a side without layers has none."""
    from openem.nb import shapegrad

    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    sim = _simulation("guide", "point", _structures("guide", None))
    sim = sim.updated_copy(boundary_spec=sim.boundary_spec.updated_copy(z=td.Boundary.pec()))
    assert shapegrad._reaches_layers(sim, td.Box(center=centre, size=size)) is said


@pytest.mark.parametrize("kind, said", [("guide", 1), ("block", 0)])
def test_the_integral_of_the_client_warns_at_an_absorbing_layer(monkeypatch, kind, said):
    import warnings
    from types import SimpleNamespace

    from openem.nb import shapegrad

    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_SHAPEGRAD", "mirror")
    shapegrad.revert()
    monkeypatch.setattr(td.Structure, "_compute_derivatives", lambda self, info, vjp_fns=None: {})
    asked = SimpleNamespace(paths=[("geometry", "size")], updated_copy=lambda **changes: None)
    sim = _simulation(kind, "point", _structures(kind, None))
    assert shapegrad.apply()
    try:
        monkeypatch.setitem(shapegrad._STATE, "sim", sim)
        with warnings.catch_warnings(record=True) as heard:
            warnings.simplefilter("always")
            sim.structures[-1]._compute_derivatives(asked)
    finally:
        shapegrad.revert()
    assert [str(w.message) for w in heard] == [shapegrad.AT_LAYERS] * said


def test_metal_under_another_body(monkeypatch):
    """It is not there for the solver, nor for the permittivity that the gradient is made with; at the
    surface of a body it would otherwise keep the cells from being averaged."""
    import openem
    from openem import scene
    from openem.scene import media

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    box = dict(size=(1.2, 1.2, 0.6), freqs=[F0])
    seen = {}
    for kind in ("hole", "covered"):
        simulation = _simulation(kind, "mode", np.array(_structures(kind, None))).updated_copy(
            run_time=1e-14, monitors=[td.PermittivityMonitor(name="eps", **box)])
        seen[kind] = openem.run(simulation)["eps"]
    for name in ("eps_xx", "eps_yy", "eps_zz"):
        hole, covered = (getattr(seen[kind], name).values for kind in ("hole", "covered"))
        assert np.array_equal(hole, covered) and len(np.unique(hole)) > 10
    assert media.as_solved(simulation).structures == simulation.structures[1:]
    held = scene.from_simulation(simulation).pec_ex
    assert held is None or not len(held)


@pytest.mark.parametrize("part", [None, 0.25, 0.5])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("way", "+-")
def test_the_transpose_of_a_mode_amplitude(monkeypatch, way, symmetric, part):
    """What a current gives as the amplitude of a mode, the transposed currents give as the field at
    its place, also where the plane lies between two grid lines (``part`` of a cell behind one). (The
    mode source that tidy3d writes gives it to a few per cent only.)"""
    import openem
    from openem import scene
    from openem.nb import field_adjoint

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    pulse, sign = td.GaussianPulse(freq0=F0, fwidth=3e13), 1 if way == "+" else -1

    def simulation(source, monitor):
        slab = td.Structure(geometry=td.Box(size=(td.inf, td.inf, 0.22)), medium=td.Medium(permittivity=9.0))
        return td.Simulation(
            size=(2.6, 0, 1.8), structures=[slab], sources=[source], monitors=[monitor], run_time=2e-13,
            shutoff=1e-7, symmetry=(0, 0, 1) if symmetric else (0, 0, 0),
            grid_spec=td.GridSpec.auto(min_steps_per_wvl=10, wavelength=1.5),
            boundary_spec=td.BoundarySpec(x=td.Boundary.pml(), y=td.Boundary.periodic(), z=td.Boundary.pml()))

    place = dict(center=(0.6 * sign, 0, 0), size=(0, td.inf, 1.1))
    spec = td.ModeSpec(num_modes=1)
    dipole = td.PointDipole(center=(-0.7 * sign, 0, 0), source_time=pulse, polarization="Ey")
    if part is not None:
        lines = simulation(dipole, td.FluxMonitor(freqs=[F0], name="flux", **place)).grid.boundaries.x
        first = int(np.searchsorted(lines, place["center"][0]))
        place["center"] = (float(lines[first] + part * (lines[first + 1] - lines[first])), 0, 0)
    forwards = simulation(dipole, td.ModeMonitor(freqs=[F0], mode_spec=spec, name="mode", **place))
    amplitude = openem.run(forwards)["mode"].amps.sel(direction=way).values.item()
    run = field_adjoint.record(forwards, scene.from_simulation(forwards))
    source = td.ModeSource(direction="-" if way == "+" else "+", mode_spec=spec, mode_index=0,
                           source_time=pulse, **place)
    there = td.FieldMonitor(center=dipole.center, size=(0, 0, 0), freqs=[F0], fields=["Ey"], name="field")
    exact = field_adjoint.transposed(simulation(source, there), run)
    assert type(exact.sources[0]).__name__ == "CustomCurrentSource"
    ratio = openem.run(exact)["field"].Ey.values.ravel()[0] / amplitude
    # -4 J for a power of 1 W, over the one cell along y; a dipole on the plane of symmetry coincides
    # with its image and counts twice
    width = run.grid.axes[1].dl[0] / 1e-6
    assert ratio == pytest.approx(-4 * width * (0.5 if symmetric else 1.0), rel=1e-4)


if __name__ == "__main__":
    print("RESULT " + json.dumps(_measure()))
