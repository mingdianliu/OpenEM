# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A permittivity from a table over the frequency: the sum of resonances that stands for it, and films in both
solvers against the closed form for a layer."""
import numpy as np
import pytest

from openem import em, rf, spec
from openem.em.fitted import fit
from openem.ui import studio

C0 = 299.792458                                   # um THz


def free(f, plasma, rate):
    return -plasma**2 / (f**2 + 1j * f * rate)


def line(f, strength, own, rate):
    return strength * own**2 / (own**2 - f**2 - 2j * f * rate)


def glass(f):
    square = (C0 * 1e12 / f)**2                   # of the wavelength in um
    return 1 + 1.04 * square / (square - 0.006) + 0.232 * square / (square - 0.02) + square / (square - 104)


METAL = lambda f: 4 + free(f, 2.2e15, 2e13) + line(f, 1.1, 8e14, 9e13)  # noqa: E731
F = np.linspace(4e14, 7e14, 21)


@pytest.mark.parametrize("eps, terms", [
    (np.full(F.size, 2.1 + 0j), 0), (3 + free(F, 2e15, 1e12), 1), (1 + free(F, 2e15, 0), 1),
    (2 + line(F, 0.5, 5.5e14, 2e13), 1), (glass(F) + 0j, 1), (METAL(F), 2),
    (2.2 + 76 / (1 - 1j * F / 1e13), 1)])
def test_the_fewest_resonances_that_run_through_a_table(eps, terms):
    medium, off = fit(F, eps)
    assert off < 2e-3 and np.allclose(medium.eps_model(F), eps, rtol=3e-3, atol=0)
    assert abs(medium.eps_model(F).imag - eps.imag).max() <= max(0.02 * eps.imag.max(), 1e-4)
    # one pair of poles for a line, two poles for free charges and for what does not swing
    assert terms <= len(getattr(medium, "poles", ())) <= 2 * terms


@pytest.mark.parametrize("seed", range(6))
def test_no_table_makes_a_medium_that_gives_power_back(seed):
    """Values that scatter by 5 %, as measured ones do: the sum stays near them and takes power up at every
    frequency, also far beyond the table."""
    at = np.random.default_rng(seed)
    eps = METAL(F)
    eps = eps.real * at.normal(1, 0.05, F.size) + 1j * eps.imag * at.uniform(0.9, 1.1, F.size)
    medium, off = fit(F, eps)
    assert off < 0.25 and medium.eps_inf >= 1 and len(medium.poles) <= 12
    far = np.geomspace(1e-3, 1e3, 20001) * F[-1]
    assert np.all(medium.eps_model(far).imag >= 0)


def test_what_is_no_table():
    for f, eps in (([1, 2], [1]), ([2, 1], [1, 1]), ([0, 1], [1, 1]), ([1, 2], [1, 1 - 1j]), ([1, 2], [1, 0]),
                   ([1, 2], [1, np.nan])):
        with pytest.raises(ValueError, match="permittivity|frequencies"):
            fit(f, eps)


def film(material, **band):
    return {"unit": "nm", **band, "materials": {"metal": material},
            "objects": [{"name": "film", "shape": "box", "center": [0, 0, 0], "size": [20, 20, 40],
                         "material": "metal"}],
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "position": 250,
                         "polarization": "x"}],
            "monitors": [{"name": name, "type": "diffraction", "axis": "z", "position": at, "direction": way}
                         for name, at, way in (("up", 350, "+"), ("down", -250, "-"))],
            "domain": {"center": [0, 0, 0], "size": [20, 20, 800]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"}}


def shares(d, tmp_path, monkeypatch) -> tuple:
    """(wavelengths in nm, returned, passed on) of a run on the processor."""
    from openem.nb import backend
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path / "work")
    studio.run(d, tmp_path)
    found = {m["monitor"]: m for m in studio.results(tmp_path)["diffraction"]}
    f = np.array(found["up"]["freq"])
    return C0 * 1e15 / f, *(np.array(found[way]["power"]).reshape(-1, f.size).sum(axis=0)
                            for way in ("up", "down"))


def layer(eps, lam, thick=40.0) -> tuple:
    k, n = 2 * np.pi / lam, np.sqrt(eps + 0j)
    r, p = (1 - n) / (1 + n), np.exp(1j * k * n * thick)
    below = 1 - r**2 * p**2
    return abs(r * (1 - p**2) / below)**2, abs((1 - r**2) * p / below)**2


@pytest.mark.parametrize("solver", ["fdtd", "fem"])
def test_a_film_over_a_band(solver, monkeypatch, tmp_path):
    """The table in the unit of the band, here the wavelength. The permittivity goes from -4 to -16 between
    its ends, which free charges through its middle would miss by far."""
    lam = np.linspace(440, 700, 27)
    eps = METAL(C0 * 1e15 / lam)
    table = [[float(x), float(e.real), float(e.imag)] for x, e in zip(lam, eps)]
    d = film({"permittivity_table": table}, wavelength={"min": 450, "max": 690, "points": 7}, solver=solver)
    if solver == "fem":
        pytest.importorskip("gmsh")
        d["wavelength"]["points"], d["mesh"] = 3, {"density": 0.6}
    built = spec.build(d)
    assert any("metal: its permittivity_table is taken as a sum of" in n for n in built.notes)
    assert spec.normalize(spec.normalize(d))["materials"]["metal"]["permittivity_table"] == table
    at, back, on = shares(d, tmp_path, monkeypatch)
    want = layer(METAL(C0 * 1e15 / at), at)
    assert len(at) in (3, 7)
    assert np.allclose(back, want[0], atol=0.004) and np.allclose(on, want[1], rtol=0.02)


def test_a_film_that_takes_nothing(monkeypatch, tmp_path):
    d = film({"permittivity": -16, "permittivity_imag": 0}, wavelength={"min": 600, "max": 600, "points": 1})
    _, back, on = shares(d, tmp_path, monkeypatch)
    want = layer(-16, 600)
    assert back == pytest.approx(want[0], abs=0.002) and on == pytest.approx(want[1], rel=0.01)
    assert back + on == pytest.approx(1, abs=1e-3)


def test_a_port_in_a_medium_from_a_table(monkeypatch, tmp_path):
    """A port in the middle between two plates 0.4 mm apart and 2 mm long: two open ends of 1 mm beside one
    another, whose impedance has a closed form."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.chdir(tmp_path)
    eps = lambda f: 3 + 2.5 / (1 - 1j * f / 20)  # noqa: E731                                     # f in GHz
    table = [[float(f), float(eps(f).real), float(eps(f).imag)] for f in np.linspace(4, 42, 39)]
    built = spec.build({
        "unit": "mm", "frequency": {"min": 5, "max": 40, "points": 8, "unit": "GHz"},
        "materials": {"board": {"permittivity_table": table}},
        "objects": [{"name": "board", "shape": "box", "center": [0, 0, 0], "size": [4, 4, 4],
                     "material": "board"}],
        "ports": [{"name": "p", "center": [0, 0, 0], "size": [0, 0.4, 0.4], "voltage_axis": "z"}],
        "domain": {"center": [0, 0, 0], "size": [2, 0.4, 0.4]},
        "boundaries": {"x": "pmc", "y": "pmc", "z": "pec"},
        "mesh": {"max_step": {"board": 0.05}}})
    found = rf.solve(built.sim, built.ports, built.freqs, verbose=False).z_in("p")
    n = np.sqrt(eps(built.freqs / 1e9))
    admittance = -2j * n / em.ETA_0 * np.tan(2 * np.pi * built.freqs * n * 1e3 / em.C_0)
    want = np.conj(1 / admittance)               # ports count time as exp(+j w t), media as exp(-i w t)
    assert np.allclose(found, want, rtol=5e-3)


@pytest.mark.parametrize("material, words", [
    ({"permittivity_table": [[500, 2, 0]]}, "at least two rows"),
    ({"permittivity_table": [[500, 2, 0], [500, 2, 0]]}, "increase"),
    ({"permittivity_table": [[500, 2, 0], [700, 2, -0.1]]}, "0 or more"),
    ({"permittivity_table": [[500, 2, 0], [700, 2]]}, "3"),
    ({"permittivity_table": [[500, 2, 0], [700, 2, 0]], "loss_tangent": 0.1}, "takes no other"),
    ({"permittivity_table": [[610, 2, 0], [700, 2, 0]]}, "has to cover the band"),
    ({"permittivity": 0, "permittivity_imag": 0}, "a permittivity of 0")])
def test_tables_that_are_refused(material, words):
    with pytest.raises(spec.SpecError, match=words):
        spec.normalize(film(material, wavelength={"min": 600, "max": 650, "points": 3}))


def test_cells_and_names_go_by_the_table():
    """In units of the frequency: the cells of a metal are those of its permittivity at the middle."""
    f = np.linspace(4e14, 7e14, 31)
    d = film({"permittivity_table": [[float(x * 1e-12), float(e.real), float(e.imag)]
                                     for x, e in zip(f, METAL(f))]},
             frequency={"min": 450, "max": 650, "unit": "THz", "points": 3})
    lines = np.asarray(spec.build(d).sim.grid.boundaries.z) * 1e3
    fades = C0 * 1e3 / 550 / (2 * np.pi * np.sqrt(METAL(5.5e14)).imag)
    assert np.diff(lines[np.abs(lines) < 21]).max() < fades / 5 * 1.001
    assert spec.material_label(d["materials"]["metal"]) == "permittivity from a table of 31 rows"
    assert isinstance(fit(f, np.full(31, 2.0 + 0j))[0], em.Medium)
