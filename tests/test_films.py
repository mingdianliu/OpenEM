# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Films of metal that leave the domain: when a wave along one grows in a perfectly matched layer, what the
builder says then, and the wave itself against the dispersion relation of the film."""
import numpy as np
import pytest

from openem import em, films, rf, spec

METAL = {"permittivity": -11.2251, "permittivity_imag": 1.57052}
WAVELENGTH = 290.0                                # nm
K0 = 2 * np.pi / WAVELENGTH


@pytest.fixture(autouse=True)
def a_solver(monkeypatch, tmp_path):
    """The solver on the processor where there is no CuPy, and the raw files of the runs out of the way."""
    from openem.nb import backend
    try:
        import cupy  # noqa: F401
    except ImportError:
        monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)


def _film(thick=12.0, side="slow_absorber", length=800.0, **more) -> dict:
    """A film in free space, one cell deep, with a port for the wave along it at each end."""
    def end(name, x, direction):
        return {"name": name, "type": "wave", "center": [x, 0, 0], "size": [0, 1200, 10],
                "direction": direction, "near_index": _index(thick).real}

    return {"unit": "nm", "wavelength": {"min": WAVELENGTH, "max": WAVELENGTH, "points": 1},
            "objects": [{"name": "film", "shape": "box", "center": [0, 0, 0], "size": [length, thick, 30],
                         "material": METAL}],
            "ports": [end("1", -length / 2, "+"), end("2", length / 2, "-")], "drive": ["1"],
            "domain": {"center": [0, 0, 0], "size": [length, 1200, 10]},
            "boundaries": {"x": side, "y": "pec", "z": "periodic"},
            "mesh": {"one_cell": "z", "cells_per_wavelength": 30, "min_cells": {"film": [0, 10, 0]}}, **more}


def _index(thick: float) -> complex:
    """The index of the wave whose field along the film is even across it, the slower one of the two:
    ``b / (eps tanh(b d / 2)) + a = 0`` with the decay ``a`` outside and ``b`` inside, by Newton's method."""
    eps = METAL["permittivity"] + 1j * METAL["permittivity_imag"]

    def off(n):
        a, b = np.sqrt(n * n - 1), np.sqrt(n * n - eps)
        return b / eps / np.tanh(b * K0 * thick / 2) + a

    n, step = 1.2 + 0.03j, 1e-6
    for _ in range(60):
        n -= off(n) * 2 * step / (off(n + step) - off(n - step))
    assert abs(off(n)) < 1e-9
    return complex(n)


def _upper(k, thick: float, outside: float):
    """Frequencies of the upper of the two waves along a film of free charges without loss, in units of their
    plasma frequency ``w_p``, for wave numbers and a thickness in units of ``w_p / c`` and its inverse."""
    low, high = np.full_like(k, 1e-6), np.minimum(1, k / np.sqrt(outside)) * (1 - 1e-12)
    for _ in range(80):                           # the last change of sign below the light line
        w = (low + high) / 2
        a, b = np.sqrt(k * k - outside * w * w), np.sqrt(k * k + 1 - w * w)
        below = (1 - 1 / w ** 2) * a + outside * b * np.tanh(b * thick / 2) < 0
        low, high = np.where(below, w, low), np.where(below, high, w)
    return low


@pytest.mark.parametrize("outside, limit", [(1.0, 1.45), (2.25, 1.25), (12.0, 1.05)])
def test_only_a_thin_film_has_a_wave_that_runs_against_its_crests(outside, limit):
    k = np.geomspace(1.2 * np.sqrt(outside), 40, 4000)
    assert np.diff(_upper(k, limit - 0.1, outside)).min() < -1e-9
    assert np.diff(_upper(k, limit + 0.05, outside)).min() > -1e-9
    assert limit + 0.05 <= films.THIN


def test_the_skin_depth():
    """Of free charges far below their plasma frequency it is c / w_p, of a conductor sqrt(2 / (w mu s))."""
    freq, plasma = 1e13, 2e15
    assert films.skin_depth(1 - (plasma / freq) ** 2, freq) == pytest.approx(
        299.792458e12 / (2 * np.pi * plasma), rel=1e-4)
    loss = 5.8e7 / (2 * np.pi * 1e9 * 8.8541878128e-12)
    assert films.skin_depth(1 + 1j * loss, 1e9) == pytest.approx(2.0898, rel=1e-3)


def test_how_thick_is_what_leaves():
    low, high = (0, 0, 0), (10, 8, 6)

    def thick(*boxes, axis=0, side=1, walls=()):
        return films.thickness([tuple(map(np.array, b)) for b in boxes], low, high, axis, side, walls)

    film = ((-1, 3, -1), (11, 4, 7))
    assert thick(film) == thick(film, side=0) == {0: 1}
    assert thick(film, ((-1, 4, -1), (11, 6, 7))) == {0: 3, 1: 3}              # two that touch are one
    assert thick(film, ((-1, 5, -1), (11, 6, 7))) == {0: 1, 1: 1}
    assert thick(film, ((-1, 4, -1), (9, 6, 7))) == {0: 1}                     # the second one ends before
    assert thick(((-1, 3, 2), (11, 6, 4))) == {0: 2}                           # a strip: its smaller width
    assert thick(((-1, 0, -1), (11, 1, 7)), walls=((1, 0),)) == {0: 2}         # with its image behind a wall
    assert thick(((-1, 0, -1), (11, 1, 7))) == {}                              # it goes on through that side
    assert thick(((-1, -1, -1), (11, 9, 7))) == {}


def test_how_thick_is_a_slanted_film():
    """One of thickness 1 at 30 degrees to the x axis, that leaves through both sides across it."""
    way, off = np.array([np.sqrt(3) / 2, 0.5]), np.array([-0.25, np.sqrt(3) / 4])
    strip = np.array([-20 * way + off, 20 * way + off, 20 * way - off, -20 * way - off])
    (low, high, slant), = films.cuts([strip], 0, 3.0)
    assert (low + high) / 2 == pytest.approx(np.sqrt(3)) and high - low == pytest.approx(2 / np.sqrt(3))
    assert (high - low) * slant == pytest.approx(1)
    assert len(films.cuts([strip, strip / [1, 2]], 0, 3.0)) == 2                 # one with a hole: two parts


def test_a_slanted_film_that_leaves_is_told():
    """The film of this model turned into a strip across it that leaves through one side only."""
    d = _film(side="pml")
    size, h = d["domain"]["size"], 6.0
    d.update(ports=[], sources=[{"type": "dipole", "center": [0, 30, 0], "polarization": "y"}])
    del d["drive"]
    film = d["objects"][0]
    way = np.array([size[0], size[1] / 2]) / np.hypot(size[0], size[1] / 2)
    off, far = h * np.array([-way[1], way[0]]), -2 * size[0] * way           # from the middle on
    film.pop("center"), film.pop("size")
    film.update(shape="polygon", axis="z", range=[-1e3, 1e3],
                vertices=[p.tolist() for p in (far + off, off, -off, far - off)])
    built = spec.build(d)
    told, = (w for w in built.warnings if "film of metal" in w)
    assert "12 nm thick, 0.87 of its skin depth, leaves the domain at x-." in told
    assert built.side_asks == {"x": ["slow_absorber", "pml"]}
    d["domain"]["center"] = [0, size[1] / 4 - 50, 0]                         # it ends 50 nm below the film
    d["boundaries"] = {"x": "pml", "y": "pml", "z": "periodic"}
    assert spec.build(d).side_asks == {"x": ["slow_absorber", "pml"], "y": ["slow_absorber", "pml"]}
    d["boundaries"]["x"] = ["slow_absorber", "pml"]
    assert spec.build(d).side_asks == {"y": ["slow_absorber", "pml"]}


def test_a_thin_film_that_leaves_is_told():
    built = spec.build(_film(side=["pml", "absorber"]))
    told, = (w for w in built.warnings if "film of metal" in w)
    assert told.startswith("film: a film of metal 12 nm thick, 0.87 of its skin depth, leaves the domain at "
                           "x-, x+")
    assert built.side_asks == {"x": ["slow_absorber", "slow_absorber"]}
    for quiet in (_film(), _film(thick=28.0, side="pml")):
        built = spec.build(quiet)
        assert not built.side_asks and not any("film of metal" in w for w in built.warnings)
    short = _film(side="pml")
    short["objects"][0]["size"][0] = 400
    short["ports"] = []
    short["sources"] = [{"type": "dipole", "center": [0, 30, 0], "polarization": "y"}]
    del short["drive"]
    assert not spec.build(short).side_asks


def test_the_slow_absorber_of_a_description():
    sides = spec.build(_film(side=["slow_absorber", "pml"], thick=28.0)).sim.boundary_spec.x
    assert sides.minus == em.Absorber(num_layers=sides.minus.num_layers) and sides.plus == em.PML()
    with pytest.raises(spec.SpecError, match='a "slow_absorber": take "pml"'):
        spec.normalize(_film(solver="fem"))
    wave = {"unit": "um", "wavelength": {"min": 1, "max": 1, "points": 1},
            "objects": [{"name": "plate", "shape": "box", "center": [0, 0, 0], "size": [1, 1, 0.2],
                         "material": {"permittivity": 4}}],
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "+", "position": -1, "angle": 20,
                         "towards": "x", "polarization": "x"}],
            "domain": {"center": [0, 0, 0], "size": [1, 1, 3]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": "slow_absorber"}}
    with pytest.raises(spec.SpecError, match="sends much of a wave at an angle back"):
        spec.normalize(wave)
    guide = {"unit": "um", "wavelength": {"min": 1, "max": 1, "points": 1}, "modes": {"axis": "z"},
             "objects": [{"name": "core", "shape": "box", "center": [0, 0, 0], "size": [1, 1, 1],
                          "material": {"permittivity": 4}}],
             "boundaries": {"x": "slow_absorber"}}
    with pytest.raises(spec.SpecError, match="a cross-section ends in a"):
        spec.normalize(guide)


@pytest.mark.parametrize("cells, longest, deep", [(30, 1, 2), (12, 1, 2), (30, 20, None)])
def test_how_deep_the_slow_absorber_is(cells, longest, deep):
    """Two wavelengths at the lowest frequency, or as much as doubles the grid."""
    d = _film(side=["pml", "slow_absorber"], thick=28.0)
    d["wavelength"] = {"min": WAVELENGTH, "max": longest * WAVELENGTH, "points": longest}
    d["mesh"]["cells_per_wavelength"] = cells
    sim, told = (built := spec.build(d)).sim, " ".join(built.notes)
    n, step = sim.boundary_spec.x.plus.num_layers, np.diff(sim.grid.boundaries.to_dict["x"])[-1] * 1e3
    if deep:
        assert n == np.ceil(deep * WAVELENGTH / step) and f"x+ {n}, two wavelengths" in told
    else:
        usual = sim.updated_copy(boundary_spec=sim.boundary_spec.updated_copy(
            x=em.Boundary(minus=em.PML(), plus=em.Absorber())))
        ratio = np.prod(sim.grid.num_cells) / np.prod(usual.grid.num_cells)
        assert 1.9 < ratio <= 2 and "more than the grid can take" in told


def test_what_the_slow_absorber_sends_back(tmp_path):
    """A wave in a dense medium, on a grid on which 40 cells are half a wavelength and send back 10 %."""
    from openem.ui import studio
    medium = {"permittivity": 12.25}
    studio.run({"unit": "um", "wavelength": {"min": 3.5, "max": 3.5, "points": 1}, "background": medium,
                "objects": [{"name": "the same", "shape": "box", "center": [0, 0, 0], "size": [1, 1, 0.1],
                             "material": medium}],
                "sources": [{"type": "plane_wave", "axis": "z", "position": -1, "polarization": "x"}],
                "domain": {"center": [0, 0, 0], "size": [0.05, 0.05, 4]},
                "boundaries": {"x": "periodic", "y": "periodic", "z": ["pml", "slow_absorber"]},
                "monitors": [{"name": "back", "type": "flux", "center": [0, 0, -1.5], "size": [1, 1, 0]}],
                "mesh": {"cells_per_wavelength": 80}}, tmp_path)
    assert abs(studio.results(tmp_path)["flux"][0]["value"][0]) < 1e-4


def test_a_wave_along_a_thin_film():
    """A film of 12 nm, 0.87 skin depths: the index and the loss of the wave along it."""
    built, n = spec.build(_film()), _index(12.0)
    data = rf.solve(built.sim, built.ports, built.freqs, drive=built.drive, verbose=False)
    s21 = complex(np.ravel(data.s_param("2", "1"))[0])
    assert 20 * np.log10(abs(s21)) == pytest.approx(-20 * np.log10(np.e) * n.imag * K0 * 800, abs=0.08)
    turned = np.angle(s21 * np.exp(1j * n.real * K0 * 800))           # fields go as exp(j w t) there
    assert abs(turned) / (K0 * 800) < 0.0015
