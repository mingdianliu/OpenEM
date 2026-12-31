# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The options of current sources: where on the grid a current goes, and how much of it."""

import numpy as np
import pytest

import openem
from openem import em, scene

F0 = 2.0e14
PULSE = em.GaussianPulse(freq0=F0, fwidth=3e13)


@pytest.fixture(autouse=True)
def cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def _sim(sources, size=(1.0, 1.0, 1.0), **more):
    return em.Simulation(**{**dict(
        size=size, run_time=1e-13, grid_spec=em.GridSpec.uniform(0.05), sources=sources,
        boundary_spec=em.BoundarySpec.all_sides(em.PML(num_layers=8))), **more})


def _laid(sim, only: int = 0):
    """The current of a source: its density (A/um^2) on the grid, the places, and the cell volumes (um^3)."""
    sc = scene.from_simulation(sim)
    d = sc.dipoles[only]
    grid = sc.grid
    volume = (grid.yee_h_dual_volumes() if d.magnetic else grid.yee_dual_volumes())[d.component]
    index = tuple(d.indices.T)
    dense = np.zeros(sc.shape)
    np.add.at(dense, index, d.coef * 1e-12)
    from openem import colocate
    places = colocate.sample_coords(grid, (0, 0, 0), sc.shape, ("H" if d.magnetic else "E") + "xyz"[d.component])
    return dense, [p * 1e6 for p in places], volume * 1e18


@pytest.mark.parametrize("pol", ["Ex", "Ez", "Hy"])
def test_a_block_of_current_keeps_its_size_and_place(pol):
    box = dict(center=(0.07, -0.03, 0.02), size=(0.31, 0.22, 0.4))
    source = em.UniformCurrentSource(polarization=pol, source_time=PULSE, **box)
    dense, places, volume = _laid(_sim([source]))
    total = np.sum(dense * volume)
    assert total == pytest.approx(np.prod(box["size"]), rel=1e-6) and dense.max() == pytest.approx(1.0)
    for ax in range(3):
        across = np.sum(dense * volume, axis=tuple(a for a in range(3) if a != ax))
        assert np.sum(across * places[ax]) / total == pytest.approx(box["center"][ax], abs=0.004)
    # the current through the cross-section
    dense, places, volume = _laid(_sim([source.updated_copy(current_amplitude_definition="total")]))
    ax = "xyz".index(pol[1])
    through = np.max(np.sum(dense * volume / 0.05, axis=tuple(a for a in range(3) if a != ax)))
    assert through == pytest.approx(1.0, rel=1e-6)
    # only the places in the box
    dense, places, _ = _laid(_sim([source.updated_copy(confine_to_bounds=True)]))
    for ax in range(3):
        used = places[ax][np.any(dense, axis=tuple(a for a in range(3) if a != ax))]
        assert np.all(np.abs(used - box["center"][ax]) <= box["size"][ax] / 2 + 1e-9)


def test_snapped_to_the_grid():
    at = (0.012, 0.0, -0.03)
    for make in (lambda **k: em.PointDipole(center=at, **k),
                 lambda **k: em.UniformCurrentSource(center=at, size=(0, 0, 0), **k)):
        dense, places, volume = _laid(_sim([make(polarization="Ez", source_time=PULSE, interpolate=False)]))
        (i, j, k), = np.argwhere(dense)
        assert dense[i, j, k] * volume[i, j, k] == pytest.approx(1.0, rel=1e-6)
        for ax, n in enumerate((i, j, k)):
            assert abs(places[ax][n] - at[ax]) == pytest.approx(np.abs(places[ax] - at[ax]).min(), abs=1e-12)


def test_a_sheet_of_magnetic_current():
    """It sends a wave of the field |H| = K / (2 eta) to both sides; as a sheet of electric current
    sends |E| = eta K / 2."""
    eta = 376.730313
    for pol, name, want in (("Hy", "Hy", 0.5 / eta), ("Ex", "Ex", 0.5 * eta)):
        sim = _sim([em.UniformCurrentSource(size=(em.inf, em.inf, 0), center=(0, 0, 0.013), polarization=pol,
                                            source_time=PULSE)], size=(0.1, 0.1, 2.0),
                   boundary_spec=em.BoundarySpec.pml(z=True), monitors=[
            em.FieldMonitor(center=(0, 0, z), size=(0, 0, 0), freqs=[F0], name=n) for n, z in (("a", 0.6), ("b", -0.6))])
        data = openem.run(sim)
        for n in "ab":
            assert abs(getattr(data[n], name).values.item()) == pytest.approx(want, rel=0.005)


@pytest.mark.parametrize("sign, pol", [(1, "Ey"), (-1, "Ex"), (-1, "Ey")])
def test_with_a_symmetry_it_has_its_image(sign, pol):
    """The current on the upper side and its image give what both give without the symmetry."""
    probe = [em.FieldMonitor(center=(0.2, 0.1, 0.15), size=(0.1, 0.1, 0.1), freqs=[F0], name="at")]
    one = em.UniformCurrentSource(center=(0.2, 0, 0), size=(0.2, 0.3, 0.1), polarization=pol, source_time=PULSE)
    other = one.updated_copy(center=(-0.2, 0, 0))
    s = sign * (-1 if pol == "Ex" else 1)
    if s < 0:
        other = other.updated_copy(source_time=PULSE.updated_copy(phase=np.pi))
    half = openem.run(_sim([one], monitors=probe, symmetry=(sign, 0, 0)))["at"]
    whole = openem.run(_sim([one, other], monitors=probe))["at"]
    e = [np.stack([getattr(d, c).values for c in ("Ex", "Ey", "Ez")]) for d in (half, whole)]
    assert np.abs(e[0] - e[1]).max() < 1e-4 * np.abs(e[1]).max()


def test_on_a_plane_where_it_must_vanish():
    source = em.UniformCurrentSource(size=(0, 0.2, 0.2), polarization="Ey", source_time=PULSE)
    with pytest.raises(ValueError, match="must vanish"):
        scene.from_simulation(_sim([source], symmetry=(-1, 0, 0)))
