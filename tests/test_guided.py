# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The modes on a plane of a simulation (:mod:`openem.scene.guided`): cut out of the grid, solved,
normalized, and found again in recorded fields.

Two kinds of reference: Tidy3D's local mode solver on the same grid and the same permittivities,
which has to agree to rounding, and fields put together from the modes themselves."""

import numpy as np
import pytest

from openem import colocate, em
from openem.grid import YEE_ON_EDGE
from openem.scene import boundaries, guided, modes

F0 = 1.934e14


def _vec(axis: int, along, first, second) -> tuple:
    """A vector from its component along ``axis`` and those along the two others in turn."""
    out = [first, second]
    out.insert(axis, along)
    return tuple(out)


def _strip(lib, axis: int, *, symmetry=(0, 0), spec=None, offset=0.0, medium=None, num_freqs=1):
    """A silicon strip in glass along ``axis``, its wide side along the first of the other axes."""
    spec = spec or lib.ModeSpec(num_modes=2, target_neff=3.4)
    size = _vec(axis, 0, 1.6, 1.2)
    source = lib.ModeSource(center=_vec(axis, -0.4, offset, 0), size=size, direction="+",
                            mode_spec=spec, num_freqs=num_freqs,
                            source_time=lib.GaussianPulse(freq0=F0, fwidth=F0 / 10))
    monitor = lib.ModeMonitor(center=_vec(axis, 0.32, offset, 0), size=size, name="m",
                              freqs=[0.97 * F0, F0, 1.03 * F0], mode_spec=spec)
    return lib.Simulation(
        size=_vec(axis, 1.2, 2.0, 1.6), medium=lib.Medium(permittivity=1.444 ** 2),
        symmetry=_vec(axis, 0, *symmetry), grid_spec=lib.GridSpec.uniform(dl=0.04),
        structures=[lib.Structure(geometry=lib.Box(center=(0, 0, 0), size=_vec(axis, lib.inf, 0.5, 0.22)),
                                  medium=medium or lib.Medium(permittivity=3.48 ** 2))],
        sources=[source], monitors=[monitor], run_time=2e-13,
        boundary_spec=lib.BoundarySpec.all_sides(lib.PML(num_layers=6)))


def _modes_of(sim):
    grid = boundaries.build_grid(sim)
    cut = guided.cut(sim, grid, sim.monitors[0])
    return grid, cut, guided.over_frequencies(cut, sim.monitors[0].mode_spec, sim.monitors[0].freqs)


CASES = {"x": (0, {}), "y": (1, {}), "z": (2, {}), "beside the axis": (0, {"offset": 0.113}),
         "both mirrors, x": (0, {"symmetry": (-1, 1)}), "both mirrors, y": (1, {"symmetry": (-1, 1)}),
         "one mirror, z": (2, {"symmetry": (0, 1)}), "broadband": (0, {"num_freqs": 5})}


@pytest.mark.parametrize("name", CASES)
def test_the_source_is_the_one_of_tidy3ds_mode_solver(name, monkeypatch):
    """Profiles, effective index and the watt they carry, component by component."""
    td = pytest.importorskip("tidy3d")
    from openem.scene import media, subpixel
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_MODE_CACHE", "0")
    axis, options = CASES[name]
    sim = _strip(td, axis, **options)
    with subpixel.local_subpixel(True):
        grid = boundaries.build_grid(sim)
        theirs = modes.mode_source(sim, sim.sources[0], grid)
        monkeypatch.setattr(modes, "is_own", lambda _: True)
        ours = modes.mode_source(sim, sim.sources[0], grid)
        assert media.own_averaging(sim, "Ex")
    assert ours.n_eff == pytest.approx(theirs.n_eff, rel=1e-9)
    turn = np.vdot(ours.ey_inc, theirs.ey_inc)
    for part in ("ey_inc", "ez_inc", "hy_inc", "hz_inc"):
        a, b = getattr(ours, part) * turn / abs(turn), getattr(theirs, part)
        np.testing.assert_allclose(a, b, atol=1e-5 * max(np.abs(theirs.ey_inc).max() if part[0] == "e"
                                                         else np.abs(theirs.hz_inc).max(), 1e-30))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_the_polarization_asked_for_comes_first(axis):
    """The fundamental mode of the wide strip has its field along the wide side."""
    for wanted, index, te in (("te", 0, True), ("tm", 0, False), (None, 0, True)):
        sim = _strip(em, axis, spec=em.ModeSpec(num_modes=2, target_neff=3.4, filter_pol=wanted))
        _, cut, found = _modes_of(sim)
        assert (guided.te_fraction(found[1], axis)[index] > 0.5) == te


@pytest.mark.parametrize("symmetry", [(-1, 1), (-1, 0), (0, 1)])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_half_a_plane_gives_the_modes_of_the_whole(axis, symmetry):
    spec = em.ModeSpec(num_modes=1, target_neff=3.4)
    _, _, whole = _modes_of(_strip(em, axis, spec=spec))
    _, cut, half = _modes_of(_strip(em, axis, spec=spec, symmetry=symmetry))
    assert any(cut.section.mirror)
    for a, b in zip(whole, half):
        assert a.n_eff[0] == pytest.approx(b.n_eff[0], rel=1e-9)
        for p, q in ((a.E, b.E), (a.H, b.H)):
            assert p.shape == q.shape
            turn = np.vdot(q, p)
            np.testing.assert_allclose(q * turn / abs(turn), p, atol=1e-5 * np.abs(p).max())


def _recorded(cut, grid, freqs, waves):
    """The phasors that a monitor stores when the modes ``waves`` = [(modes at every frequency,
    index, amplitude)] go through its plane: six arrays (nf, nx, ny, nz) over the cells around it."""
    s = cut.section
    n = [grid.axes[a].n for a in range(3)]
    n[s.normal] = 3
    raw = np.zeros((6, len(freqs), *n), dtype=np.complex128)
    start = s.at - 1
    for c, letter in enumerate("EH"):
        for d, a in enumerate((*s.axes, s.normal)):
            name = letter + "xyz"[a]
            x = grid.axes[s.normal]
            where = (x.edges[:-1] if YEE_ON_EDGE[name][s.normal] else x.centers)[start:start + 3]
            for f, freq in enumerate(freqs):
                for per_freq, index, amplitude in waves:
                    m = per_freq[f]
                    k = 2 * np.pi * freq / 2.99792458e8 * m.n_eff[index].real
                    k = k if m.direction == "+" else -k
                    plane = np.zeros((grid.axes[s.axes[0]].n, grid.axes[s.axes[1]].n), complex)
                    plane[tuple(slice(*w) for w in s.whole)] = (m.E, m.H)[c][d][..., index]
                    plane = s.turn(plane)
                    for i, w in enumerate(where):
                        at = [slice(None)] * 3
                        at[s.normal] = i
                        raw[(3 * c + a, f, *at)] += amplitude * plane * np.exp(1j * k * (w - x.edges[s.at]))
    origin = [0, 0, 0]
    origin[s.normal] = start
    return raw, lambda name: colocate.sample_coords(grid, tuple(origin), tuple(n), name)


@pytest.mark.parametrize("symmetry", [(0, 0), (-1, 1)])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_monitor_finds_the_amplitudes_that_were_put_in(axis, symmetry):
    """Two modes forward and one backward at once: every amplitude comes back, and what was not
    put in stays out."""
    spec = em.ModeSpec(num_modes=1 if symmetry[0] else 2, target_neff=3.4)
    sim = _strip(em, axis, symmetry=symmetry, spec=spec)
    grid, cut, found = _modes_of(sim)
    back = [m.reversed() for m in found]
    waves = [(found, 0, 0.8 + 0.1j), (back, 0, 0.2j)]
    if not symmetry[0]:
        waves.append((found, 1, -0.3))
    freqs = sim.monitors[0].freqs
    raw, sampled = _recorded(cut, grid, freqs, waves)
    data = guided.monitor_data(sim, grid, sim.monitors[0], raw, sampled)
    ahead, behind = (data.amps.sel(direction=d).values for d in "+-")
    np.testing.assert_allclose(ahead[:, 0], 0.8 + 0.1j, atol=1e-9)
    np.testing.assert_allclose(behind[:, 0], 0.2j, atol=1e-9)
    if not symmetry[0]:
        np.testing.assert_allclose(ahead[:, 1], -0.3, atol=1e-9)
        np.testing.assert_allclose(behind[:, 1], 0.0, atol=1e-9)
    assert data.n_eff.shape == (3, spec.num_modes) and np.all(np.diff(data.n_eff.values[:, 0]) > 0)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_mode_solver_monitor_returns_the_profiles_in_their_places(axis):
    """The field of the fundamental mode is largest inside the strip and lies along its wide side,
    and its power through the plane is one watt."""
    base = _strip(em, axis)
    mon = base.monitors[0]
    first, second = (a for a in range(3) if a != axis)
    for colocate_it in (True, False):
        probe = em.ModeSolverMonitor(center=mon.center, size=mon.size, freqs=mon.freqs, name="p",
                                     mode_spec=mon.mode_spec, colocate=colocate_it)
        data = guided.solver_data(base, boundaries.build_grid(base), probe)
        main = getattr(data, "E" + "xyz"[first]).isel(f=1, mode_index=0)
        assert main.dims == ("x", "y", "z") and main.shape[axis] == 1
        assert all(np.all(np.diff(main["xyz"[a]].values) > 0) for a in (first, second))
        peak = np.unravel_index(np.argmax(np.abs(main.values)), main.shape)
        assert abs(main["xyz"[first]].values[peak[first]]) < 0.25
        assert abs(main["xyz"[second]].values[peak[second]]) < 0.15
        assert np.all(data.te_fraction.values[:, 0] > 0.9)
    data = guided.solver_data(base, boundaries.build_grid(base), probe.updated_copy(colocate=True))
    e = [getattr(data, "E" + "xyz"[a]).isel(f=1, mode_index=0).squeeze().values for a in (first, second)]
    h = [getattr(data, "H" + "xyz"[a]).isel(f=1, mode_index=0).squeeze().values for a in (first, second)]
    sign = -1.0 if axis == 1 else 1.0                       # x cross z points against y
    power = sign * 0.5 * np.sum(e[0] * h[1].conj() - e[1] * h[0].conj()).real * 0.04 ** 2
    assert power == pytest.approx(1.0, abs=0.02)            # up to the half cell between E and H


def test_a_run_carries_the_mode_from_the_source_to_the_monitor(monkeypatch):
    """A straight strip on the numpy solver: 1 W sent in arrives, all of it in the mode sent, and
    the profile and the index are those that ModeSolver gives without a run."""
    import openem

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    plane = dict(size=(0, 1.4, 1.2), mode_spec=em.ModeSpec(num_modes=2))
    sim = em.Simulation(
        size=(1.6, 1.6, 1.4), run_time=2e-13, grid_spec=em.GridSpec.uniform(dl=0.05),
        boundary_spec=em.BoundarySpec.all_sides(em.PML(num_layers=8)),
        structures=[em.Structure(geometry=em.Box(size=(em.inf, 0.5, 0.25)),
                                 medium=em.Medium(permittivity=12.1))],
        sources=[em.ModeSource(center=(-0.5, 0, 0), direction="+", mode_index=0, **plane,
                               source_time=em.GaussianPulse(freq0=F0, fwidth=F0 / 10))],
        monitors=[em.ModeMonitor(center=(0.4, 0, 0), freqs=[F0], name="amps", **plane),
                  em.FluxMonitor(center=(0.4, 0, 0), size=(0, 1.4, 1.2), freqs=[F0], name="flux")])
    data = openem.run(sim, task_name="one_watt", verbose=False)
    ahead = np.abs(data["amps"].amps.sel(direction="+", f=F0).values) ** 2
    back = np.abs(data["amps"].amps.sel(direction="-", f=F0).values) ** 2
    assert ahead[0] == pytest.approx(1.0, abs=5e-3)
    assert ahead[0] == pytest.approx(float(data["flux"].flux.values[0]), rel=1e-3)
    assert ahead[1] < 1e-6 and back.max() < 1e-3
    alone = em.ModeSolver(simulation=sim, plane=em.Box(center=(0.4, 0, 0), size=(0, 1.4, 1.2)),
                          mode_spec=plane["mode_spec"], freqs=[F0]).solve()
    np.testing.assert_allclose(alone.n_complex.values, data["amps"].n_complex.values, rtol=1e-10)


def test_a_background_that_conducts_is_refused():
    sim = em.Simulation(
        size=(1, 1, 1), medium=em.PECMedium(), run_time=1e-13, grid_spec=em.GridSpec.uniform(dl=0.1),
        structures=[em.Structure(geometry=em.Box(size=(0.6, 0.4, em.inf)), medium=em.Medium())])
    solver = em.ModeSolver(simulation=sim, plane=em.Box(size=(1, 1, 0)), mode_spec=em.ModeSpec(),
                           freqs=[6e14])
    with pytest.raises(NotImplementedError, match="background of the simulation is a conductor"):
        solver.solve()


# --- the order of the modes, fewer frequencies, and what a monitor keeps ---------------------------

BAND = np.linspace(1.8e14, 2.1e14, 7)


def _rib(lib, **spec):
    """A strip with five modes of either polarization."""
    return lib.Simulation(
        size=(1.2, 2.4, 2.0), medium=lib.Medium(permittivity=1.444 ** 2), run_time=2e-13,
        grid_spec=lib.GridSpec.uniform(dl=0.05),
        boundary_spec=lib.BoundarySpec.all_sides(lib.PML(num_layers=6)),
        structures=[lib.Structure(geometry=lib.Box(size=(lib.inf, 0.8, 0.3)),
                                  medium=lib.Medium(permittivity=12.1))],
        sources=[lib.PointDipole(polarization="Ey", source_time=lib.GaussianPulse(freq0=2e14, fwidth=2e13))],
        monitors=[lib.ModeMonitor(size=(0, 2, 1.6), name="m", freqs=BAND,
                                  mode_spec=lib.ModeSpec(num_modes=5, **spec))])


def _alone(sim, **fields):
    mon = sim.monitors[0]
    return em.ModeSolver(simulation=sim, plane=em.Box(size=mon.size), mode_spec=mon.mode_spec,
                         freqs=BAND, **fields).solve()


def _theirs(sim, monkeypatch):
    from openem.scene import subpixel
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_MODE_CACHE", "0")
    with subpixel.local_subpixel(True):
        return modes.mode_solver_data(sim, sim.monitors[0])


ORDERS = [dict(sort_key="TE_fraction"), dict(sort_key="mode_area"), dict(sort_order="ascending"),
          dict(sort_reference=2.0), dict(sort_key="wg_TE_fraction"), dict(sort_key="wg_TM_fraction"),
          dict(sort_key="TE_fraction", track_freq="lowest"), dict(sort_key="TE_fraction", track_freq=None),
          dict(sort_key="fill_fraction_box", bounding_box=(1, 0.8, 0.3)), dict(keep_modes=2),
          dict(filter_key="TE_fraction", filter_reference=0.5, filter_order="under"),
          dict(filter_key="n_eff", filter_reference=1.6, keep_modes="filtered", sort_key="TE_fraction"),
          dict(filter_key="n_eff", filter_reference=1.9, keep_modes="filtered", track_freq=None)]


@pytest.mark.parametrize("order", ORDERS, ids=lambda o: " ".join(map(str, o.values())))
def test_modes_come_in_the_order_asked_for(order, monkeypatch):
    """The same modes in the same places as from Tidy3D's mode solver."""
    td = pytest.importorskip("tidy3d")

    def spec(lib):
        box = {"bounding_box": lib.Box(size=order["bounding_box"])} if "bounding_box" in order else {}
        return lib.ModeSortSpec(**{**order, **box})

    ours, theirs = _alone(_rib(em, sort_spec=spec(em))), _theirs(_rib(td, sort_spec=spec(td)), monkeypatch)
    np.testing.assert_allclose(ours.n_complex.values, theirs.n_complex.values, rtol=1e-8)


@pytest.mark.parametrize("make, off", [
    (lambda lib: lib.ModeInterpSpec.uniform(num_points=3), 1e-2),
    (lambda lib: lib.ModeInterpSpec.cheb(num_points=5), 5e-4),
    (lambda lib: lib.ModeInterpSpec.custom(freqs=[1.8e14, 1.9e14, 2.0e14, 2.1e14], method="cubic"), 1e-3)])
def test_modes_solved_at_a_few_frequencies(make, off, monkeypatch):
    td = pytest.importorskip("tidy3d")
    solved, ours = _alone(_rib(em)), _alone(_rib(em, interp_spec=make(em)))
    theirs = _theirs(_rib(td, interp_spec=make(td)), monkeypatch)
    np.testing.assert_allclose(ours.n_complex.values, theirs.n_complex.values, rtol=1e-8)
    np.testing.assert_allclose(ours.n_complex.values, solved.n_complex.values, atol=off)
    np.testing.assert_allclose(ours.Ey.values, solved.Ey.values,
                               atol=20 * off * np.abs(solved.Ey.values).max())
    fewer = _alone(_rib(em, interp_spec=make(em).updated_copy(reduce_data=True)))
    np.testing.assert_array_equal(fewer.Ey.f.values, make(em).sampling_points(BAND))


def test_what_a_mode_specification_refuses():
    with pytest.raises(ValueError, match="needs a bounding_box"):
        em.ModeSortSpec(sort_key="fill_fraction_box")
    with pytest.raises(ValueError, match="use sort_spec alone"):
        em.ModeSpec(filter_pol="te", sort_spec=em.ModeSortSpec(sort_key="mode_area"))
    with pytest.raises(ValueError, match="at least 4"):
        em.ModeInterpSpec.uniform(num_points=3, method="cubic")
    with pytest.raises(ValueError, match="track_freq"):
        em.ModeSpec(interp_spec=em.ModeInterpSpec.cheb(num_points=3),
                    sort_spec=em.ModeSortSpec(track_freq=None))
    with pytest.raises(NotImplementedError, match="angle_rotation"):
        _alone(_rib(em, angle_rotation=True))
    with pytest.raises(ValueError, match="no mode passes"):
        _alone(_rib(em, sort_spec=em.ModeSortSpec(filter_key="n_eff", filter_reference=4,
                                                  keep_modes="filtered")))


@pytest.mark.parametrize("loss", [0.0, 0.05])
def test_a_monitor_keeps_the_fields_and_splits_modes_with_a_loss(loss):
    """With a loss the modes are orthogonal in the products without the conjugate, so only those
    give back exactly the amplitudes that were put in."""
    spec = em.ModeSpec(num_modes=2, target_neff=3.4)
    sim = _strip(em, 0, spec=spec, medium=em.Medium(permittivity=3.48 ** 2, conductivity=loss))
    mon = sim.monitors[0].updated_copy(conjugated_dot_product=False, store_fields_direction="-",
                                          colocate=False)
    grid, cut, found = _modes_of(sim)
    waves = [(found, 0, 0.8 + 0.1j), (found, 1, -0.3), ([m.reversed() for m in found], 0, 0.2j)]
    raw, sampled = _recorded(cut, grid, mon.freqs, waves)
    data = guided.monitor_data(sim, grid, mon, raw, sampled)
    np.testing.assert_allclose(data.amps.sel(direction="+").values, [[0.8 + 0.1j, -0.3]] * 3, atol=1e-9)
    np.testing.assert_allclose(data.amps.sel(direction="-").values, [[0.2j, 0]] * 3, atol=1e-9)
    alone = em.ModeSolver(simulation=sim, plane=em.Box(center=mon.center, size=mon.size), mode_spec=spec,
                          freqs=mon.freqs, direction="-", colocate=False).solve()
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        np.testing.assert_array_equal(getattr(data, name).values, getattr(alone, name).values)
