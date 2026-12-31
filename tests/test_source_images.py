# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A source on one side of a plane of symmetry (``openem.scene.images``): the fields are those of the
source and of its mirror image, that is the fields of the source alone and their own mirror image."""
import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

F0 = 2.0e14
PULSE = td.GaussianPulse(freq0=F0, fwidth=4e13)
#: The sign with which a component comes back across a plane: E along the normal turns, and H the other way.
TURNS = {name: [(-1 if (name[1] == a) == (name[0] == "E") else 1) for a in "xyz"]
         for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")}


def _current():
    at = dict(x=[0.0], y=[-0.2, 0.0, 0.2], z=[-0.1, 0.1], f=[F0])
    values = np.random.default_rng(0).normal(size=(2, 1, 3, 2, 1))
    return td.FieldDataset(Ey=td.ScalarFieldDataArray(values[0] + 0.5j, coords=at),
                           Hz=td.ScalarFieldDataArray(100 * values[1], coords=at))


SOURCES = {
    "mode": dict(kind=td.ModeSource, center=(0.6, 0.5, 0), size=(0, 0.8, 0.8), direction="-",
                 mode_spec=td.ModeSpec(num_modes=1)),
    "beam": dict(kind=td.GaussianBeam, center=(0.0, 0.5, 0.3), size=(0.8, 0.7, 0), direction="-",
                 waist_radius=0.4, pol_angle=0.4),
    "current": dict(kind=td.CustomCurrentSource, center=(0.1, 0.5, 0.05), size=(0, 0.4, 0.2),
                    current_dataset=_current()),
    "touching": dict(kind=td.CustomCurrentSource, center=(0.1, 0.2, 0.05), size=(0, 0.4, 0.2),
                     current_dataset=_current())}


def _fields(monkeypatch, name, symmetry):
    import openem

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_EPS_CACHE", "")
    given = dict(SOURCES[name])
    source = given.pop("kind")(source_time=PULSE, **given)
    guides = [td.Structure(medium=td.Medium(permittivity=6.0),
                           geometry=td.Box(center=(0, y, 0), size=(td.inf, 0.3, 0.3))) for y in (-0.5, 0.5)]
    simulation = td.Simulation(
        size=(2.0, 2.0, 1.2), run_time=4e-14, shutoff=0, symmetry=symmetry, structures=guides,
        sources=[source], grid_spec=td.GridSpec.uniform(dl=0.1),
        boundary_spec=td.BoundarySpec.all_sides(td.PML(num_layers=6)),
        monitors=[td.FieldMonitor(size=(1.6, 1.6, 0.8), freqs=[F0], name="field", colocate=False)])
    return openem.run(simulation)["field"].field_components


@pytest.mark.parametrize("name", list(SOURCES))
@pytest.mark.parametrize("symmetry", [(0, 1, 0), (0, -1, 0), (-1, 0, 0)], ids=str)
def test_the_fields_are_those_of_the_source_and_its_image(monkeypatch, name, symmetry):
    axis = int(np.flatnonzero(symmetry)[0])
    if axis == 0 and name != "mode":
        pytest.skip("too near to that plane")
    alone, both = _fields(monkeypatch, name, (0, 0, 0)), _fields(monkeypatch, name, symmetry)
    largest = {field: max(np.abs(v.values).max() for c, v in both.items() if c[0] == field) for field in "EH"}
    for component, values in both.items():
        single, a = alone[component], "xyz"[axis]
        at = np.asarray(values[a])
        inside = (at > -0.75) & (at < 0.75)
        here = single.interp({a: at[inside]}).values
        there = np.moveaxis(np.moveaxis(single.interp({a: -at[inside]}).values, axis, 0), 0, axis)
        want = here + symmetry[axis] * TURNS[component][axis] * there
        assert np.abs(values.isel({a: inside}).values - want).max() < 2e-3 * largest[component[0]], component


def test_what_crosses_the_plane_without_being_symmetric_is_refused():
    from openem.scene import images

    def simulation(center, size):
        return td.Simulation(
            size=(2, 2, 1.2), run_time=1e-14, symmetry=(0, 1, 0), grid_spec=td.GridSpec.uniform(dl=0.1),
            sources=[td.CustomCurrentSource(center=center, size=size, source_time=PULSE,
                                            current_dataset=_current())])

    for center, size, planes in (((0, 0, 0), (0, 1, 1), 0), ((0, 0.5, 0), (0, 1, 1), 1),
                                 ((0, 0, 0), (0, td.inf, 1), 0)):
        sim = simulation(center, size)
        assert len(images.beside(sim, sim.sources[0])) == planes
        half = images.halved(sim)
        assert half.sources[0].source_time.amplitude == 0.5 ** planes and (half is sim) == (planes == 0)
    sim = simulation((0, 0.2, 0), (0, 1.4, 1))
    with pytest.raises(NotImplementedError, match="crosses the plane"):
        images.beside(sim, sim.sources[0])
