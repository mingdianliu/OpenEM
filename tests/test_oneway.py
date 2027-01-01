# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""ABCBoundary, ModeABCBoundary, InternalAbsorber and the frame of a source."""

import numpy as np
import pytest

from openem import em

F0, WIDTH = 2.0e14, 3e13


@pytest.fixture(autouse=True)
def cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def _slab(lib, axis: int = 2, way: str = "+", eps: float = 2.25, sigma: float = 0.0, cells: int = 1,
          bloch: float | None = None, **side):
    """A plane wave in a medium between two such sides; the monitor behind the source sees what comes
    back."""
    def turned(along, across):
        out = [across] * 3
        out[axis] = along
        return tuple(out)

    s = 1 if way == "+" else -1
    around = lib.Boundary.periodic() if bloch is None else lib.Boundary.bloch(bloch)
    sides = {"xyz"[a]: around for a in range(3)}
    sides["xyz"[axis]] = lib.Boundary(minus=lib.ABCBoundary(**side), plus=lib.ABCBoundary(**side))
    return lib.Simulation(
        size=turned(3.0, 0.02 * cells), run_time=2.5e-13, shutoff=0,
        grid_spec=lib.GridSpec.uniform(0.02),
        medium=lib.Medium(permittivity=eps, conductivity=sigma),
        sources=[lib.PlaneWave(center=turned(-0.7 * s, 0), size=turned(0, lib.inf), direction=way,
                               source_time=lib.GaussianPulse(freq0=F0, fwidth=WIDTH))],
        monitors=[lib.FluxMonitor(center=turned(x * s, 0), size=turned(0, lib.inf), name=name,
                                  freqs=[0.8 * F0, F0, 1.2 * F0]) for x, name in ((-1.1, "back"), (0.5, "on"))],
        boundary_spec=lib.BoundarySpec(**sides))


def _returned(sim, way: str = "+") -> np.ndarray:
    import openem
    data = openem.run(sim)
    s = 1 if way == "+" else -1
    assert np.all(data["on"].flux.values * s > 0)
    return -s * np.asarray(data["back"].flux.values / (s * data["on"].flux.values))


@pytest.mark.parametrize("own, axis, way", [(True, 2, "+"), (True, 0, "-"), (False, 1, "+")])
def test_a_wave_leaves(own, axis, way):
    lib = em if own else pytest.importorskip("tidy3d")
    back = np.abs(_returned(_slab(lib, axis, way), way))
    # away from the central frequency a source along x or y sends that little back itself
    assert back[1] < 1e-8 and back.max() < (1e-6 if axis == 2 else 1e-4)
    # taken for another medium it is the interface between the two
    n, m = 1.5, 2.0
    there = _returned(_slab(lib, axis, way, permittivity=m ** 2), way)
    r = ((n - m) / (n + m)) ** 2
    assert there[1] == pytest.approx(r / (1 - r), rel=0.02)
    assert there == pytest.approx(np.full(3, r / (1 - r)), rel=0.02 if axis == 2 else 0.12)


def _wire(lib, inside: bool, spec=None, frame: bool = False, short: float = 1.3):
    """A silicon wire along x with a mode sent to the right, which ends in a one-way plane."""
    plane = dict(size=(0, 1.6, 1.4))
    modes = lib.ModeSpec(num_modes=1, target_neff=3.4)
    side = lib.ModeABCBoundary(plane=lib.Box(center=(0.6, 0, 0), **plane), mode_spec=modes, freq_spec=spec)
    more, at = {}, {"minus": lib.PML(num_layers=10), "plus": side}
    if inside:
        at["plus"] = lib.PML(num_layers=10)
        more["internal_absorbers"] = [lib.InternalAbsorber(
            center=(0.9, 0, 0), size=(0, 1.4, 1.2), direction="+", boundary_spec=side)]
    pml = lib.Boundary.pml(num_layers=8)
    source = dict(frame=lib.PECFrame()) if frame else {}
    return lib.Simulation(
        size=(2 * short, 1.8, 1.6), run_time=2.0e-13, grid_spec=lib.GridSpec.uniform(0.05),
        structures=[lib.Structure(geometry=lib.Box(size=(20.0, 0.5, 0.25)),
                                  medium=lib.Medium(permittivity=12.0))],
        sources=[lib.ModeSource(center=(-0.8, 0, 0), direction="+", mode_spec=modes,
                                source_time=lib.GaussianPulse(freq0=F0, fwidth=WIDTH), **plane, **source)],
        monitors=[lib.ModeMonitor(center=(0.3, 0, 0), freqs=np.linspace(0.85, 1.15, 5) * F0, name="at",
                                  mode_spec=modes, **plane),
                  lib.FluxMonitor(center=(1.1, 0, 0), size=(0, 1.0, 0.8), freqs=[F0], name="behind")],
        boundary_spec=lib.BoundarySpec(x=lib.Boundary(**at), y=pml, z=pml), **more)


@pytest.mark.parametrize("inside, frame", [(True, False), (False, True)])
def test_the_metal_tidy3d_adds_is_no_material(inside, frame, monkeypatch, tmp_path, add_on):
    """Its averaging puts the frames of sources and absorbers, and the plate behind an absorber, into the
    permittivity. They are not in the scene, nor in what is stored for a simulation without them."""
    td = pytest.importorskip("tidy3d")
    from openem.scene import build, media
    monkeypatch.setenv("OPENEM_SUBPIXEL", "extras")
    monkeypatch.setattr(media, "EPS_CACHE_DIR", tmp_path)
    framed = _wire(td, inside)
    if frame:                                 # smaller than the plane there: Tidy3D wants it off the layers
        source = framed.sources[0].updated_copy(size=(0, 1.1, 0.9), frame=td.PECFrame())
        framed = framed.updated_copy(sources=[source])
    plain = media.without_frames(framed)
    assert plain is not framed and media.without_frames(plain) is plain
    scene = build.from_simulation(framed)
    stored = {p: np.load(p)["eps"] for p in tmp_path.glob("*.npz")}
    assert stored and min(e.real.min() for e in stored.values()) > 0.99
    assert min(float(np.min(getattr(scene, f"eps_{c}"))) for c in ("ex", "ey", "ez")) > 0.99
    # an entry of an old version, which had them, is asked for again
    path, good = next(iter(stored.items()))
    bad = good.copy()
    bad[3, 3, 3] = -1e8
    np.savez_compressed(path, eps=bad)
    build.from_simulation(framed)
    assert np.array_equal(np.load(path)["eps"], good)


@pytest.mark.parametrize("own, inside", [(True, False), (True, True), (False, False), (False, True)])
def test_a_mode_leaves(own, inside):
    import openem
    lib = em if own else pytest.importorskip("tidy3d")
    data = openem.run(_wire(lib, inside))
    amps = data["at"].amps
    on, back = (np.abs(amps.sel(direction=d).values[:, 0]) for d in "+-")
    assert on == pytest.approx(np.ones(5), abs=0.02)
    assert back[2] < 0.002 and back.max() < 0.09
    if inside:
        assert abs(data["behind"].flux.values[0]) < 1e-6


def test_a_mode_leaves_over_a_band():
    import openem
    band = em.BroadbandModeABCSpec(frequency_range=(0.8 * F0, 1.2 * F0))
    back = {}
    for name, spec in (("one", None), ("band", band)):
        amps = openem.run(_wire(em, False, spec))["at"].amps
        back[name] = np.abs(amps.sel(direction="-").values[:, 0])
    assert back["band"].max() < 0.5 * back["one"].max()


def test_a_frame_around_a_source():
    import openem
    plain, framed = (openem.run(_wire(em, False, frame=f))["at"].amps.sel(direction="+").values[2, 0]
                     for f in (False, True))
    assert abs(framed / plain - 1) < 0.02


def test_scene_and_file(tmp_path):
    from openem import scene, serialize
    sc = scene.from_simulation(_wire(em, True, em.BroadbandModeABCSpec(frequency_range=(0.8 * F0, 1.2 * F0))))
    plane, = sc.one_way
    assert plane.axis == 0 and plane.way == 1 and len(plane.pole) == 2 and sc.pec_ey.size
    path = str(tmp_path / "scene.npz")
    serialize.save(sc, path)
    again, = serialize.load(path).one_way
    for a, b in ((plane.a, again.a), (plane.b, again.b), (plane.ranges, again.ranges),
                 (plane.pole, again.pole), (plane.comps, again.comps)):
        assert np.array_equal(np.array(a, dtype=float), np.array(b, dtype=float))
    with pytest.raises(ValueError, match="two cells inside"):
        sim = _wire(em, True)
        scene.from_simulation(sim.updated_copy(boundary_spec=em.BoundarySpec.pec(True, True, True),
                                               internal_absorbers=[
            sim.internal_absorbers[0].updated_copy(center=(1.25, 0, 0))]))


def _box(bloch=None, **more):
    """A dipole in the corner of a box whose sides all let waves out."""
    side = em.Boundary(minus=em.ABCBoundary(), plus=em.ABCBoundary())
    return em.Simulation(**{**dict(
        size=(0.9, 1.0, 1.1), run_time=2e-13, shutoff=0, grid_spec=em.GridSpec.uniform(0.05),
        medium=em.Medium(permittivity=2.0),
        structures=[em.Structure(geometry=em.Box(center=(0.5, 0, 0), size=(0.4, 0.4, 5)),
                                 medium=em.Medium(permittivity=6.0))],
        sources=[em.PointDipole(center=(0.2, -0.25, 0.3), polarization="Ey",
                                source_time=em.GaussianPulse(freq0=F0, fwidth=WIDTH))],
        monitors=[em.FluxMonitor(size=(0.8, 0.9, 1.0), freqs=[F0], name="out"),
                  em.FieldMonitor(center=(-0.2, 0.2, 0), size=(0.2, 0.2, 0.2), freqs=[F0], name="at"),
                  em.FieldTimeMonitor(size=(0, 0, 0), name="late")],
        boundary_spec=em.BoundarySpec(x=side if bloch is None else em.Boundary.bloch(bloch), y=side,
                                      z=side)), **more})


def test_a_box_of_such_sides_stays_quiet():
    """Where the planes meet they share an edge: nothing grows there, in many steps after the pulse."""
    import openem
    e = np.abs(openem.run(_box(run_time=1.5e-12, monitors=[
        em.FieldTimeMonitor(size=(0, 0, 0), name="late")]))["late"].Ey.values.ravel())
    n = e.size
    assert e[n // 2:].max() < 1e-4 * e.max() and e[-n // 10:].max() < 1.5 * e[n // 2:].max()


@pytest.mark.parametrize("bloch", [None, 0.1])
def test_both_solvers_agree(monkeypatch, bloch):
    pytest.importorskip("cupy")
    import openem
    sims = [_box(bloch)] + ([_wire(em, True), _slab(em, cells=4, permittivity=4.0)] if bloch is None else [])
    for sim in sims:
        out = []
        for engine in ("cpu", "gpu"):
            monkeypatch.setenv("OPENEM_ENGINE", engine)
            data = openem.run(sim)
            kept = ("flux", "amps", "Ex", "Ey", "Hz")
            out.append(np.concatenate([np.ravel(getattr(d, n).values) for d in data.data for n in kept
                                       if getattr(d, n, None) is not None and "late" != d.monitor.name]))
        assert np.abs(out[0] - out[1]).max() < 2e-4 * np.abs(out[0]).max()


def _rings(halves, band: bool = False, steps: int = 6000):
    """A square guide of metal, closed at both ends, whose half width in cells changes from layer to
    layer, with a plane for its first mode and two dipoles that stop early."""
    dl, n = 1000.0, max(halves)
    f0 = 1.55 * em.C_0 / (4 * n * dl)
    plane = dict(size=(2 * n * dl, 2 * n * dl, 0))
    edge = em.ModeABCBoundary(
        plane=em.Box(center=(0, 0, 3 * dl), **plane), mode_spec=em.ModeSpec(num_modes=1, target_neff=0.7),
        freq_spec=em.BroadbandModeABCSpec(frequency_range=(0.9 * f0, 1.1 * f0)) if band else f0)
    tall = len(halves) * dl
    sim = em.Simulation(
        center=(0, 0, tall / 2), size=(2 * (n + 1) * dl, 2 * (n + 1) * dl, tall), run_time=1, shutoff=0,
        structures=[em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=em.PECMedium()), *(
            em.Structure(geometry=em.Box(center=(0, 0, (k + 0.5) * dl), size=(2 * h * dl, 2 * h * dl, dl)),
                         medium=em.Medium()) for k, h in enumerate(halves))],
        sources=[em.PointDipole(center=(1.5 * dl, 0.5 * dl, 5 * dl), polarization=p,
                                source_time=em.GaussianPulse(freq0=f0, fwidth=f0 / 4)) for p in ("Ex", "Ez")],
        monitors=[em.FieldTimeMonitor(name="at", center=(0.5 * dl, 0.5 * dl, 5.5 * dl), size=(0, 0, 0),
                                      fields=["Ex", "Ez"], interval=20)],
        internal_absorbers=[em.InternalAbsorber(center=(0, 0, 2 * dl), direction="-", boundary_spec=edge,
                                                **plane)],
        grid_spec=em.GridSpec.uniform(dl), boundary_spec=em.BoundarySpec.pec(True, True, True))
    return sim.updated_copy(run_time=steps * sim.dt)


@pytest.mark.parametrize("band", [False, True])
def test_a_plane_gives_no_power_where_the_guide_changes(band, monkeypatch):
    """Nothing but the plane can take power here, or give any: the fields have to die out."""
    import openem
    from openem.nb.backend import DivergenceError
    from openem.scene import oneway

    def late(sim) -> float:
        at = openem.run(sim)["at"]
        size = np.hypot(*(np.abs(np.ravel(getattr(at, c).values)) for c in ("Ex", "Ez")))
        return size[-size.size // 8:].max() / size.max()

    narrower, wider = _rings([6] * 3 + [5] * 13, band), _rings([5] * 6 + [6] * 10, band)
    assert late(narrower) < 1e-3 and late(wider) < 2e-3
    monkeypatch.setattr(oneway, "_uneven", lambda *args: False)
    with pytest.raises(DivergenceError, match="exploded after the source stopped"):
        late(wider)                                 # the plane alone: it grows from here on
    monkeypatch.setenv("OPENEM_NB_ALLOW_NONFINITE", "1")
    assert late(wider) > 1e-2


def test_a_plane_over_a_band_that_gives_no_power():
    from openem.scene.oneway import _passive
    f = np.linspace(1.2, 1.7, 7)                    # in units of the cut-off
    dt = 0.05 / np.pi / f.mean()
    a, b, terms = _passive(f, np.sqrt(1 - 1 / f ** 2), 0 * f, dt)

    def admittance(z):
        return a + b * (z + 1) / (z - 1) + sum(g / (z - 2 + w + d + (1 - d) / z) for w, d, g in terms)

    circle = np.exp(1j * np.concatenate([np.geomspace(1e-5, 1e-2, 1000), np.linspace(1e-2, 3.14, 100000)]))
    assert admittance(circle).real.min() > 0
    f = np.linspace(1.2, 1.7, 50)
    there, wanted = admittance(np.exp(2j * np.pi * f * dt)), np.sqrt(1 - 1 / f ** 2)
    assert np.abs((there - wanted) / (there + wanted)).max() < 1e-3
    assert _passive(f, np.full(50, 1.5), 0 * f, dt) == (1.5, 0.0, ())


def test_where_a_plane_is_made_one_that_gives_no_power(tmp_path, capsys):
    from openem import scene, serialize
    same, other = (scene.from_simulation(_rings(h, True)) for h in ([6] * 16, [6] * 12 + [5] * 4))
    assert same.one_way[0].pole and not same.one_way[0].terms
    assert other.one_way[0].terms and not other.one_way[0].pole
    layer = np.ravel_multi_index((7, 7, 2), other.shape)
    assert layer in other.pec_ez and layer not in same.pec_ez
    path = str(tmp_path / "scene.npz")
    serialize.save(other, path)
    assert serialize.load(path).one_way[0].terms == other.one_way[0].terms
    # a mode with a field along the guide cannot do without it
    sim = _rings([6] * 12 + [5] * 4)
    part, = sim.internal_absorbers
    edge = part.boundary_spec.updated_copy(mode_spec=em.ModeSpec(num_modes=1, target_neff=0.3),
                                           freq_spec=1.1 * np.sqrt(2) * em.C_0 / 24e3)
    tm = scene.from_simulation(sim.updated_copy(internal_absorbers=[part.updated_copy(boundary_spec=edge)]))
    assert layer not in tm.pec_ez and "can grow without end" in capsys.readouterr().out


MM = 1e3
#: A little above the cut-off of TE11 in a tube of 8 mm of radius, in Hz
F_TUBE = 1.3 * 1.8412 * em.C_0 / (2 * np.pi * 8 * MM)


def _tube(wall: float, x: float = 0.0, low: float = -em.inf, high: float = em.inf, pin: float = 0.0) -> list:
    """A tube of 8 mm of radius along z, with a wire of the radius ``pin`` in it or none."""
    middle, length = (0.0, em.inf) if np.isinf(high) else (MM * (low + high) / 2, MM * (high - low))
    return [em.Structure(medium=medium, geometry=em.Cylinder(
                center=(MM * x, 0, middle), radius=MM * r, length=length, axis=2))
            for r, medium in ((8 + wall, em.PECMedium()), (8, em.Medium()), (pin, em.PECMedium())) if r]


def _in_a_window(bodies: list, size=(20.0, 20.0), symmetry=(0, 0, 0), index: float = 0.64) -> em.Simulation:
    """Guides along z that end in the domain at a plane of this size, which they may be smaller than."""
    window = dict(size=(MM * size[0], MM * size[1], 0))
    spec = em.ModeSpec(num_modes=1, target_neff=index)
    edge = em.ModeABCBoundary(plane=em.Box(center=(0, 0, 0), **window), mode_spec=spec, freq_spec=F_TUBE)
    return em.Simulation(
        size=(60 * MM, 40 * MM, 24 * MM), run_time=1e-9, structures=bodies, symmetry=symmetry,
        sources=[em.ModeSource(center=(0, 0, -4 * MM), direction="+", mode_spec=spec, mode_index=0,
                               source_time=em.GaussianPulse(freq0=F_TUBE, fwidth=F_TUBE / 10), **window)],
        internal_absorbers=[em.InternalAbsorber(center=(0, 0, -8 * MM), direction="-", boundary_spec=edge,
                                                **window)],
        subpixel=em.SubpixelSpec(pec=em.PECConformal()), attrs={"openem": {"conformal": True}},
        grid_spec=em.GridSpec.uniform(MM), boundary_spec=em.BoundarySpec.all_sides(em.PML()))


def _closed(sim, monkeypatch) -> tuple:
    """The conductors of a scene with the rule for the parts of a plane and without it, and where the two
    differ: ``(with, without, {component: places in the grid})``."""
    from openem.scene import build, oneway
    with_it = build.from_simulation(sim)
    with monkeypatch.context() as m:
        m.setattr(oneway, "_without_power", lambda *a: {})
        without = build.from_simulation(sim)
    shape = with_it.grid.shape
    more = {c: np.array(np.unravel_index(np.setdiff1d(getattr(with_it, f"pec_{c}"), getattr(
        without, f"pec_{c}")), shape)).T for c in ("ex", "ey", "ez")}
    assert all(np.isin(getattr(without, f"pec_{c}"), getattr(with_it, f"pec_{c}")).all() for c in more)
    return with_it, without, more


@pytest.mark.parametrize("bodies, size, index", [
    (_tube(8), (20, 20), 0.64),                                          # the corners end inside the wall
    ([em.Structure(geometry=em.Box(size=(MM * 4, MM * 4, em.inf)), medium=em.Medium(permittivity=9))],
     (20, 20), 2.0),                                                     # no walls at all
    ([em.Structure(geometry=em.Box(center=(0, y * MM, 0), size=(x, MM * h, em.inf)), medium=em.PECMedium())
      for x, y, h in ((em.inf, -9, 4), (MM * 4, -3.5, 1))], (20, 16), 1.0)])    # a strip over its ground
def test_a_plane_with_one_part_stays_as_it_is(bodies, size, index, monkeypatch):
    with_it, without, more = _closed(_in_a_window(bodies, size, index=index), monkeypatch)
    for c, places in more.items():
        assert not places.size and np.array_equal(getattr(with_it, f"pec_{c}"), getattr(without, f"pec_{c}"))


@pytest.mark.parametrize("symmetry", [(0, 0, 0), (-1, 1, 0)])
def test_the_corners_of_a_plane_outside_its_tube_are_closed(symmetry, monkeypatch):
    from openem import oneway as stepped
    from openem.scene import build, oneway
    sim = _in_a_window(_tube(3), (20, 20), symmetry)
    scene, _, more = _closed(sim, monkeypatch)
    assert not more["ez"].size and len(more["ex"]) == len(more["ey"]) > 40
    x, y, z = (0.5 * (a.edges[1:] + a.edges[:-1]) * 1e3 for a in scene.grid.axes)          # in mm
    for c in ("ex", "ey"):
        i, j, k = more[c].T
        assert np.unique(k).size == 1 and abs(z[k[0]] + 8) < 1
        assert np.hypot(np.abs(x[i]), np.abs(y[j])).min() > 10 and np.abs([x[i], y[j]]).max() < 11
    _no_field_of_the_mode(sim, scene.grid, more)
    # the plane leaves them alone, and the values that it steps are those inside the tube
    table, size = stepped.table(scene), int(np.prod(scene.grid.shape))
    i, j, _ = np.unravel_index(table.at % size, scene.grid.shape)
    ends = [[x[n] for x in q] for q, n in (((x, scene.grid.axes[0].edges * 1e3), i),
                                           ((y, scene.grid.axes[1].edges * 1e3), j))]
    r = np.hypot(np.where(table.comp == 0, *ends[0]), np.where(table.comp == 1, *ends[1]))
    assert r.size > 100 and r.max() < 9
    # what it does to a mode without a field along the guide stays inside as well
    monkeypatch.setattr(oneway, "_uneven", lambda *a: True)
    repaired = build.from_simulation(sim).pec_ez
    i, j, k = np.unravel_index(np.setdiff1d(repaired, scene.pec_ez), scene.grid.shape)
    x, y = (a.edges * 1e3 for a in scene.grid.axes[:2])
    assert i.size > 40 and np.unique(k).size == 1 and np.hypot(x[i], y[j]).max() <= 8 + 1e-9


def _no_field_of_the_mode(sim, grid, more: dict) -> None:
    """The mode of the port has none in the parts that are closed, so its source and its monitor, which weigh
    with it, see the same parts as the plane."""
    from openem.scene import guided
    spec = sim.internal_absorbers[0].boundary_spec
    this = guided.cut(sim, grid, spec.plane)
    mode = guided.solve(this, spec.mode_spec, F_TUBE)
    first = [lo for lo, _ in this.section.whole]
    for d, c in enumerate(("ex", "ey")):
        field = np.abs(mode.E[d, ..., 0])
        i, j = (more[c][:, k] - first[k] for k in (0, 1))
        inside = (i >= 0) & (i < field.shape[0]) & (j >= 0) & (j < field.shape[1])
        assert inside.any() and field[i[inside], j[inside]].max() < 1e-9 * field.max()


def test_two_cables_in_one_plane_both_keep_it(monkeypatch):
    """With one mode on both: what lies between and around them is closed, and nothing in them."""
    sim = _in_a_window(_tube(3, 13, pin=2) + _tube(3, -13, pin=2), (50, 24), (1, 0, 0), index=1.0)
    scene, _, more = _closed(sim, monkeypatch)
    x, y, _ = (0.5 * (a.edges[1:] + a.edges[:-1]) * 1e3 for a in scene.grid.axes)
    for c in ("ex", "ey"):
        i, j, _ = more[c].T
        assert i.size > 100 and np.hypot(np.abs(x[i]) - 13, y[j]).min() > 10
    _no_field_of_the_mode(sim, scene.grid, more)


def _sent_back(wall: float, monkeypatch, opened: bool, uneven: bool) -> complex:
    """S11 of a closed wave port at the foot of a tube, whose other end is open or has a plate with a hole and
    a metal end behind it."""
    from openem import rf
    from openem.scene import oneway
    monkeypatch.setattr(oneway, "_uneven", lambda *a: uneven)
    disc = dict(axis=2, radius=MM * (8 + wall))
    bodies = _tube(wall, low=-12, high=8) + [em.Structure(medium=em.PECMedium(), geometry=em.Cylinder(
        center=(0, 0, -8 * MM), length=8 * MM, **disc))]
    if not opened:
        bodies += [em.Structure(geometry=em.Cylinder(center=(0, 0, 5.5 * MM), length=MM, **disc),
                                medium=em.PECMedium()),
                   em.Structure(medium=em.Medium(), geometry=em.Cylinder(
                       center=(0, 0, 5.5 * MM), length=MM, axis=2, radius=4 * MM)),
                   em.Structure(geometry=em.Cylinder(center=(0, 0, 9 * MM), length=2 * MM, **disc),
                                medium=em.PECMedium())]
    sim = em.Simulation(
        size=(40 * MM, 40 * MM, 40 * MM), run_time=3e-9, shutoff=1e-9, structures=bodies, symmetry=(-1, 1, 0),
        subpixel=em.SubpixelSpec(pec=em.PECConformal()), attrs={"openem": {"conformal": True}},
        grid_spec=em.GridSpec.uniform(MM), boundary_spec=em.BoundarySpec.all_sides(em.PML()))
    port = rf.WavePort(name="1", center=(0, 0, -4 * MM), size=(20 * MM, 20 * MM, 0), direction="+",
                       closed=True)
    data = rf.solve(sim, [port], [F_TUBE], verbose=False)
    return complex(np.squeeze(data.s_param("1", "1")))


def test_a_closed_port_sees_nothing_outside_its_tube(monkeypatch):
    """Square ports around round tubes: how thick the wall is does not matter where nothing leaves the tube.
    Where something does, the two kinds of plane give the same but for the waves below their cut-off that
    reach from one to where S11 is read, 2.5e-5 also behind a thick wall; what a plane in the open did to
    the field around the tube was 2.1e-3."""
    thin, thick = (_sent_back(wall, monkeypatch, False, False) for wall in (3, 8))
    assert abs(thin) > 0.9 and abs(thin - thick) < 1e-6
    one, other = (_sent_back(3, monkeypatch, True, uneven) for uneven in (False, True))
    assert 0.05 < abs(one) < 0.9 and abs(one - other) < 5e-5
