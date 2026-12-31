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
