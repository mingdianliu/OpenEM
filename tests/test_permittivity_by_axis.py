# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A material with one permittivity for each axis in a description: the modes of a slab, plane waves through a
plate and the wave of a filled guide, each against the formula, and where such a material is refused."""
import numpy as np
import pytest

from openem import spec
from openem.ui import studio

C0 = 299.792458                                   # um THz, mm GHz
CRYSTAL = {"permittivity": [2.6, 3.2, 3.9]}


@pytest.fixture(autouse=True)
def a_solver(monkeypatch, tmp_path):
    """The solver on the processor where there is no CuPy, and the raw files of the runs out of the way."""
    from openem.nb import backend
    try:
        import cupy  # noqa: F401
    except ImportError:
        monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)


def _root(f, low: float, high: float) -> float:
    """The highest zero of a function between two limits that is no pole."""
    x = np.linspace(low + 1e-6, high - 1e-6, 20001)
    y = f(x)
    i = np.flatnonzero((y[1:] * y[:-1] < 0) & (abs(y[1:] - y[:-1]) < 1))[-1]
    return x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])


def test_the_modes_of_a_slab(tmp_path):
    """The wave along z with its field along y feels the second value alone, the one with its field along x
    and z the other two: ``q^2 = ez (k^2 - b^2 / ex)`` across the slab."""
    ex, ey, ez = CRYSTAL["permittivity"]
    thick, around, k = 1.2, 2.05, 2 * np.pi / 1.5
    studio.run({"unit": "um", "wavelength": {"min": 1.5, "max": 1.5, "points": 1},
                "modes": {"axis": "z", "number": 2}, "background": {"permittivity": around},
                "objects": [{"name": "core", "shape": "box", "center": [0, 0, 0], "size": [thick, 1, 2],
                             "material": CRYSTAL}],
                "domain": {"center": [0, 0, 0], "size": [6, 0.1, 1]},
                "boundaries": {"x": "pec", "y": "periodic", "z": "periodic"},
                "mesh": {"cells_per_wavelength": 40, "one_cell": "y"}}, tmp_path)
    modes = studio.overview(tmp_path)["modes"]["modes"]
    found = {round(m["share_of_e_along_x"][0]): m["index"][0] for m in modes}

    def even(square, inside, outside):
        """What is zero at the index of a mode, whose field is even across the slab."""
        def f(n):
            q, out = k * np.sqrt(np.maximum(square(n), 0)), k * np.sqrt(n * n - around)
            return q / inside * np.sin(q * thick / 2) - out / outside * np.cos(q * thick / 2)
        return f

    along_y = _root(even(lambda n: ey - n * n, 1, 1), around ** 0.5, ey ** 0.5)
    across = _root(even(lambda n: ez * (1 - n * n / ex), ez, around), around ** 0.5, ex ** 0.5)
    assert found == {0: pytest.approx(along_y, abs=2e-4), 1: pytest.approx(across, abs=2e-4)}


@pytest.mark.parametrize("polarization, angle", [("x", 0), ("y", 0), ("p", 35), ("s", 35)])
def test_a_wave_through_a_plate(tmp_path, polarization, angle):
    """Against the formula of a plate, for waves with their field along one axis and along two."""
    ex, ey, ez = CRYSTAL["permittivity"]
    thick, k, along = 0.5, 2 * np.pi, np.sin(np.radians(angle))
    wave = {"type": "plane_wave", "axis": "z", "position": -1.0, "polarization": polarization}
    if angle:
        wave |= {"angle": angle, "towards": "x"}
    studio.run({"unit": "um", "wavelength": {"min": 1, "max": 1, "points": 1},
                "objects": [{"name": "plate", "shape": "box", "center": [0, 0, 0], "size": [9, 9, thick],
                             "material": CRYSTAL}],
                "sources": [wave], "domain": {"center": [0, 0, 0], "size": [0.1, 0.1, 3]},
                "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
                "monitors": [{"name": "through", "type": "flux", "center": [0, 0, 1], "size": [1, 1, 0]}],
                "mesh": {"cells_per_wavelength": 40}}, tmp_path)
    if polarization in "xp":                      # the field in the plane of x and z
        q, out = np.sqrt(ex * (1 - along ** 2 / ez)), np.sqrt(1 - along ** 2)
        ratio = (ex / q) * out
    else:
        q, out = np.sqrt(ey - along ** 2), np.sqrt(1 - along ** 2)
        ratio = q / out
    passes = 1 / (1 + ((ratio - 1 / ratio) / 2 * np.sin(k * q * thick)) ** 2)
    got = studio.results(tmp_path)["flux"][0]["value"][0]
    assert got == pytest.approx(passes, abs=0.003)


@pytest.mark.parametrize("axis, which", [("y", 1), ("z", 2)])
def test_the_wave_of_a_filled_guide(axis, which):
    """The first mode of a rectangular guide has its field along the short side and feels that value alone."""
    wide, freq = 20.0, 9.0
    size = [0, 10, wide] if axis == "y" else [0, wide, 10]
    built = spec.build({
        "unit": "mm", "frequency": {"min": freq, "max": freq, "points": 1, "unit": "GHz"},
        "objects": [{"name": "filling", "shape": "box", "center": [0, 0, 0], "size": [60, 30, 30],
                     "material": CRYSTAL}],
        "ports": [{"name": "in", "type": "wave", "center": [-15, 0, 0], "size": size, "direction": "+"}],
        "domain": {"center": [0, 0, 0], "size": [30, *size[1:]]},
        "boundaries": {"x": "pml", "y": "pec", "z": "pec"}, "mesh": {"cells_per_wavelength": 30}})
    index = np.sqrt(CRYSTAL["permittivity"][which] - (C0 / freq / 2 / wide) ** 2)
    said = next(n for n in built.notes if "effective index" in n)
    assert float(said.split("effective index is ")[1].split()[0]) == pytest.approx(index, rel=2e-3)


def _plate(**more) -> dict:
    """A plate of a crystal in a box, lit from below."""
    return {"unit": "um", "wavelength": {"min": 1, "max": 1, "points": 1},
            "objects": [{"name": "plate", "shape": "box", "center": [0, 0, 0], "size": [9, 9, 0.5],
                         "material": CRYSTAL}],
            "sources": [{"type": "plane_wave", "axis": "z", "position": -1, "polarization": "x"}],
            "domain": {"center": [0, 0, 0], "size": [2, 2, 3]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"}, **more}


@pytest.mark.parametrize("change, why", [
    ({"background": CRYSTAL}, "the background has one permittivity"),
    ({"sources": [{"type": "plane_wave", "axis": "z", "position": 0.1, "polarization": "x"}]},
     "inside 'plate'"),
    ({"solver": "fem"}, "a permittivity for each axis"),
    ({"loss": "wideband", "objects": [{"shape": "box", "center": [0, 0, 0], "size": [9, 9, 0.5], "material": {
        **CRYSTAL, "loss_tangent": 0.01}}]}, "no loss_tangent beside a permittivity for each axis"),
    ({"materials": {"a": {**CRYSTAL, "permeability": 2}}}, "and not with permeability"),
    ({"materials": {"a": {"permittivity": [2, 0.5, 2]}}}, "permittivity"),
    ({"materials": {"a": {"permittivity": [2, 3]}}}, "permittivity"),
    ({"materials": {"a": {**CRYSTAL, "conductivity": 5e7}}}, "a metal has no permittivity for each axis")])
def test_where_it_is_refused(change, why):
    with pytest.raises(spec.SpecError, match=why):
        spec.build(_plate(**change))


@pytest.mark.parametrize("values, across, asks", [
    ([2.6, 3.2, 3.9], 9, {"x": ["slow_absorber"] * 2}), ([2.19, 2.31, 2.31], 9, {}),
    ([2.6, 3.2, 3.9], 1, {})])
def test_a_crystal_that_leaves_through_an_open_side(values, across, asks):
    built = spec.build(_plate(boundaries={"x": "pml", "y": "periodic", "z": "pml"}, objects=[
        {"name": "plate", "shape": "box", "center": [0, 0, 0], "size": [across, 9, 0.5],
         "material": {"permittivity": values}}]))
    assert built.side_asks == asks
    assert sum("a crystal" in w and "leaves the domain at x-, x+" in w for w in built.warnings) == bool(asks)


def test_the_waves_of_a_crystal_die_in_a_slow_absorber(tmp_path):
    """In a "pml" the fields of this one grow by themselves and end the run."""
    plate = {"name": "plate", "shape": "box", "center": [0, 0, 0], "size": [9, 9, 0.5],
             "material": {"permittivity": [6, 3, 12]}}

    def power(side, time) -> float:
        folder = tmp_path / f"{side} {time}"
        folder.mkdir()
        studio.run(_plate(
            objects=[plate], boundaries={"x": side, "y": "periodic", "z": "pml"},
            sources=[{"type": "dipole", "center": [0.11, 0.07, 0.05], "polarization": "x"}],
            monitors=[{"name": "up", "type": "flux", "center": [0, 0, 0.6], "size": [0.8, 0.3, 0]}],
            domain={"center": [0, 0, 0], "size": [1, 0.3, 1.5]}, mesh={"cells_per_wavelength": 6},
            run={"time": time, "shutoff": 0}), folder)
        return studio.results(folder)["flux"][0]["value"][0]

    early = power("slow_absorber", 2e-13)
    assert early > 0 and power("slow_absorber", 8e-13) == pytest.approx(early, rel=1e-5)
    with pytest.raises(RuntimeError, match="grew by itself"):
        power("pml", 8e-13)


def test_a_loss_that_is_the_same_for_all_axes():
    """It is a conductivity for each axis that gives the loss tangent at the middle of the band."""
    built = spec.build(_plate(objects=[{"name": "plate", "shape": "box", "center": [0, 0, 0],
                                        "size": [9, 9, 0.5], "material": {**CRYSTAL, "loss_tangent": 0.01}}]))
    medium = built.sim.structures[0].medium
    f0 = C0 * 1e12
    assert np.allclose(medium.eps_diagonal(f0), np.array(CRYSTAL["permittivity"]) * (1 + 0.01j), rtol=1e-4)
