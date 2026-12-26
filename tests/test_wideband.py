# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Losses that hold over a band (``"loss": "wideband"`` in a description).

1. The sums of relaxation terms (openem.wideband): numbers only, no grid and no Tidy3D.
2. A description: the key, what the builder says, and that nothing changes without the key.
3. The cells of a scene (openem.scene.wideband): what becomes relaxation terms and what stays
   a conductivity.
4. The solvers: a resonator that is all board rings as the closed form of its model says, and
   the two solvers agree.
5. Conductors: the steps of their surface impedance, the table of a scene, a resonator of two
   plates on the numpy solver, and the two solvers again.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from openem import cpml, wideband
from openem import spec as sp
from validation import boards, conductors

BAND = (1e9, 10e9)
MID = 5.5e9


# ------------------------------------------------------------ 1. the sums

def _loss(terms, freq) -> np.ndarray:
    """The imaginary part of the sum of ``terms`` at the frequencies ``freq``, without its
    sign."""
    x = 2.0 * np.pi * np.asarray(freq)[:, None] / terms.rates[None, :]
    return np.sum(terms.weights * x / (1.0 + x * x), axis=1)


@pytest.mark.parametrize("band, count", [((1e9, 10e9), 3), ((4e9, 6e9), 2), ((5e9, 5e9), 2),
                                         ((1e7, 1e10), 7)])
def test_a_constant_loss_takes_a_few_terms(band, count):
    terms = wideband.constant_loss(*band)
    assert len(terms.rates) == count
    assert np.all(terms.weights > 0.0) and np.all(np.diff(terms.rates) > 0.0)
    freq = np.geomspace(*band, 400) if band[1] > band[0] else np.array([band[0]])
    assert np.max(np.abs(_loss(terms, freq) - 1.0)) <= wideband.TOLERANCE
    assert terms.error <= wideband.TOLERANCE
    # outside the band the loss falls off: the terms are a band, not a conductivity
    assert _loss(terms, [band[0] / 300.0])[0] < 0.1 and _loss(terms, [band[1] * 300.0])[0] < 0.1


def test_a_band_must_be_a_band():
    for band in ((0.0, 1e9), (2e9, 1e9)):
        with pytest.raises(ValueError, match="a band needs"):
            wideband.constant_loss(*band)


def test_a_loss_that_stays_takes_a_permittivity_that_falls():
    eps, tan = 4.4, 0.02
    freq = np.geomspace(*BAND, 400)
    e = wideband.permittivity(freq, eps, tan, *BAND)
    assert np.max(np.abs(-e.imag / (eps * tan) - 1.0)) <= wideband.TOLERANCE
    assert np.all(np.diff(e.real) < 0.0)
    # at the middle of the band the material is the one of the description
    assert wideband.permittivity(MID, eps, tan, *BAND)[0].real == pytest.approx(eps, rel=1e-14)
    # about one and a half times the loss per decade, as causality asks (2 / pi * ln 10 for a
    # loss that stays over all frequencies, a little more inside a band that ends)
    fall = (e.real[0] - e.real[-1]) / (eps * tan)
    assert 2.0 / np.pi * np.log(10.0) < fall < 1.7
    # the same number as real_part gives, and what is left at infinite frequency
    terms = wideband.constant_loss(*BAND)
    lift = wideband.real_part(terms, MID) * eps * tan
    assert wideband.permittivity(1e15, eps, tan, *BAND)[0].real == pytest.approx(eps - lift)
    assert eps - lift == pytest.approx(4.26891, abs=1e-5)


def test_the_permittivity_at_infinite_frequency_stays_at_one_or_above():
    assert wideband.held_share(4.4, 0.02, *BAND) == 1.0
    assert wideband.held_share(1.0, 0.05, *BAND) == 0.0
    eps, tan = 1.05, 0.05
    share = wideband.held_share(eps, tan, *BAND)
    assert share == pytest.approx(0.6393, abs=1e-4)
    # the held share takes the permittivity at infinite frequency to one exactly; the rest of
    # the loss is a conductivity, which is right at the middle of the band and falls as 1 / f
    assert wideband.permittivity(1e15, eps, tan, *BAND)[0].real == pytest.approx(1.0, abs=1e-9)
    low, mid, high = wideband.permittivity([BAND[0], MID, BAND[1]], eps, tan, *BAND)
    assert mid.real == pytest.approx(eps, rel=1e-14)
    assert -mid.imag == pytest.approx(eps * tan, rel=wideband.TOLERANCE)
    assert -low.imag == pytest.approx(eps * tan * (share + (1 - share) * MID / BAND[0]), rel=0.01)
    assert -high.imag == pytest.approx(eps * tan * (share + (1 - share) * MID / BAND[1]),
                                       rel=0.01)


@pytest.mark.parametrize("band, count", [((1e9, 10e9), 5), ((4e9, 6e9), 2), ((1e7, 1e10), 8)])
def test_the_surface_impedance_of_a_conductor_takes_a_few_terms_too(band, count):
    terms = wideband.inverse_root(*band)
    assert len(terms.rates) == count and np.all(terms.weights > 0.0)
    jw = 2j * np.pi * np.geomspace(*band, 400)
    total = np.sum(terms.weights / (jw[:, None] + terms.rates[None, :]), axis=1)
    assert np.max(np.abs(total * np.sqrt(jw) - 1.0)) <= wideband.TOLERANCE
    # (j w)^(1/2) = j w (j w)^(-1/2): a resistance and a reactance of the same size
    z = jw * total
    assert np.max(np.abs(z.imag / z.real - 1.0)) < 2.5 * wideband.TOLERANCE


def test_the_closed_form_of_a_resonator_of_board():
    """Its quality factor is one over the loss tangent with the loss as a conductivity (at the
    middle of the band), and that less 1 / pi with the loss held over the band."""
    eps, tan = 4.4, 0.02
    length = boards.C0 / (2.0 * 1.1e9 * np.sqrt(eps))
    f, q = boards.resonance(5, length, eps, tan, *BAND, "narrowband")
    assert f == pytest.approx(MID, rel=1e-4) and q == pytest.approx(1.0 / tan, rel=1e-3)
    f_wide, q_wide = boards.resonance(5, length, eps, tan, *BAND, "wideband")
    assert f_wide == pytest.approx(MID, rel=1e-3)
    assert q_wide == pytest.approx(1.0 / tan - 1.0 / np.pi, rel=5e-3)
    # the first mode lies lower with the loss held over the band (the permittivity is higher
    # there), and its quality factor no longer goes with the frequency
    f1, q1 = boards.resonance(1, length, eps, tan, *BAND, "narrowband")
    f1_wide, q1_wide = boards.resonance(1, length, eps, tan, *BAND, "wideband")
    assert q1 == pytest.approx(f1 / (MID * tan), rel=2e-2)
    assert f1_wide < f1 and 49.0 < q1_wide < 52.0


def test_overlapping_modes_are_fitted_together():
    """Three resonances five widths apart on a smooth background: each alone comes out several
    percent off in its quality factor, all together are right."""
    f0, q0 = np.array([4.0, 4.5, 5.0]), np.array([40.0, 45.0, 50.0])
    poles = f0 * (1.0 + 0.5j / q0)

    def response(f):
        return (sum(a / (f - p) for a, p in zip((1.0, -0.7 + 0.2j, 0.5j), poles))
                + 0.05 * (1.0 + 0.1 * f))

    windows = [f * (1.0 + np.linspace(-2.5, 2.5, 21) / q) for f, q in zip(f0, q0)]
    fitted = boards.fit_modes(windows, [response(w) for w in windows])
    for (f, q, miss), f_want, q_want in zip(fitted, f0, q0):
        assert f == pytest.approx(f_want, rel=1e-6) and q == pytest.approx(q_want, rel=1e-4)
        assert miss < 1e-6
    alone = [boards.fit_modes([w], [response(w)])[0] for w in windows]
    assert max(abs(q / q_want - 1.0) for (_, q, _), q_want in zip(alone, q0)) > 0.02


# ------------------------------------------------------------ 2. a description

def line(loss=None, material=None, extra=None, strip="pec") -> dict:
    """A strip on a board over a ground plane, fed by a lumped port, in mm."""
    d = {
        "unit": "mm",
        "frequency": {"min": 1, "max": 10, "unit": "GHz", "points": 5},
        "materials": {"fr4": material or {"permittivity": 4.4, "loss_tangent": 0.02},
                      **(extra or {})},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, 0.8], "size": [24, 16, 1.6],
             "material": "fr4"},
            {"name": "ground", "shape": "box", "center": [0, 0, 0], "size": [24, 16, 0],
             "material": "pec"},
            {"name": "strip", "shape": "box", "center": [0, 0, 1.6], "size": [16, 3, 0],
             "material": strip},
        ],
        "ports": [{"name": "1", "center": [-8, 0, 0.8], "size": [3, 0, 1.6],
                   "voltage_axis": "z", "impedance": 50}],
        "domain": {"padding": [[4, 4], [4, 4], [0, 5]]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": {"cells_per_wavelength": 10},
    }
    return d if loss is None else {**d, "loss": loss}


def test_the_default_is_left_out_of_a_description():
    plain = sp.normalize(line())
    assert "loss" not in plain
    assert sp.normalize(line("narrowband")) == plain
    wide = sp.normalize(line("wideband"))
    assert wide["loss"] == "wideband" and sp.normalize(wide) == wide
    assert {k: v for k, v in wide.items() if k != "loss"} == plain
    with pytest.raises(sp.SpecError, match="loss must be one of"):
        sp.normalize(line("both"))


def test_what_the_builder_says_about_a_loss_tangent():
    pytest.importorskip("tidy3d")
    said = sp.build(line())
    text = " ".join(said.notes + said.warnings)
    assert "the loss is modelled as a conductivity" in text and "relaxation terms" not in text

    said = sp.build(line("wideband"))
    text = " ".join(said.notes + said.warnings)
    assert "board: the loss tangent 0.02 holds from 1 to 10 GHz, as 3 relaxation terms" in text
    assert "4.4 is the one at 5.5 GHz" in text and "4.501 at 1 GHz and 4.363 at 10 GHz" in text
    assert "modelled as a conductivity" not in text and "cannot be held" not in text

    foam = sp.build(line("wideband", {"permittivity": 1.05, "loss_tangent": 0.05}))
    assert any("cannot be held over the band in full" in w and "64 % of the loss" in w
               for w in foam.warnings)


def test_a_simulation_carries_the_band_and_marks_its_media():
    td = pytest.importorskip("tidy3d")
    from openem.ports import ATTRS_KEY
    from openem.scene import wideband as scene_wideband

    plain = sp.build(line()).sim
    assert scene_wideband.band(plain) is None
    assert not any(scene_wideband.marked(s.medium) for s in plain.structures)

    sim = sp.build(line("wideband")).sim
    assert scene_wideband.band(sim) == BAND
    marks = [scene_wideband.marked(s.medium) for s in sim.structures]
    assert marks == [type(s.medium) is td.Medium and s.medium.conductivity > 0
                     for s in sim.structures] and any(marks)
    board = next(s.medium for s in sim.structures if scene_wideband.marked(s.medium))
    assert board.attrs[ATTRS_KEY][wideband.TANGENT] == 0.02
    # apart from the marks it is the simulation that is right at the middle of the band
    assert board.permittivity == 4.4
    assert board.conductivity == pytest.approx(
        2 * np.pi * MID * cpml.EPSILON_0 * 4.4 * 0.02 * 1e-6, rel=1e-9)        # S/um
    # and the band travels with a copy
    assert scene_wideband.band(sim.updated_copy(run_time=1e-10)) == BAND


# ------------------------------------------------------------ 3. the cells of a scene

KEYS = ("ex", "ey", "ez")


def _simulation(description, monkeypatch):
    """The simulation of a description as it goes to the solver: with its first port driven,
    when it has ports."""
    from openem import rf

    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    built = sp.build(description)
    if not built.ports:
        return built.sim
    return rf.attach(built.sim, built.ports, drive=built.drive[0],
                     source_time=rf.default_source_time(built.freqs))


def _scene(description, monkeypatch):
    from openem.scene import from_simulation

    return from_simulation(_simulation(description, monkeypatch))


def _arrays(sc, name) -> list:
    return [getattr(sc, f"{name}_e{c}") for c in "xyz"]


def _flat(a) -> np.ndarray:
    return np.zeros(0) if a is None else np.asarray(a, dtype=np.float64).reshape(-1)


def _port_cells(description, monkeypatch) -> dict:
    """``{component: flat cell indices}`` of the lumped ports of a description."""
    from openem.scene import ports
    from openem.scene.boundaries import build_grid

    sim = _simulation(description, monkeypatch)
    return ports.cells(build_grid(sim), ports.plan(sim))


def test_the_loss_of_the_board_becomes_relaxation_terms(monkeypatch):
    pytest.importorskip("tidy3d")
    narrow = _scene(line(), monkeypatch)
    wide = _scene(line("wideband"), monkeypatch)
    assert narrow.dispersion is None and wide.dispersion is not None
    assert wide.shape == narrow.shape and wide.dt == narrow.dt
    d = wide.dispersion
    terms = wideband.constant_loss(*BAND)
    real0 = wideband.real_part(terms, MID)
    w0e0 = 2 * np.pi * MID * cpml.EPSILON_0
    assert np.all(np.diff(d.pole_ofs) == len(terms.rates)) and not np.any(d.am1.imag)
    cells = _port_cells(line("wideband"), monkeypatch)
    for c in range(3):
        mine = d.comp == c
        at = d.cell[mine].astype(np.int64)
        assert at.size and np.unique(at).size == at.size
        eps_n, eps_w = _flat(_arrays(narrow, "eps")[c]), _flat(_arrays(wide, "eps")[c])
        sig_n, sig_w = _flat(_arrays(narrow, "sigma")[c]), _flat(_arrays(wide, "sigma")[c])
        # a cell with terms gave them its whole conductivity, and its permittivity came down
        # by what the terms add to it at the middle of the band; that holds on the faces of
        # the board, whose cells are an average of board and air, as it does inside
        s = sig_n[at] / w0e0
        assert np.all(s > 0.0) and np.all(sig_w[at] == 0.0)
        np.testing.assert_allclose(eps_w[at], eps_n[at] - real0 * s, rtol=1e-12)
        # the terms of a cell are those of the band, scaled by its loss
        first = d.pole_ofs[np.flatnonzero(mine)]
        np.testing.assert_allclose(d.g[mine], [np.sum(2.0 * d.b[o:o + 3].real) for o in first],
                                   rtol=1e-12)
        np.testing.assert_allclose(d.g[mine], s * (d.g[mine][0] / s[0]), rtol=1e-12)
        # no cell of a perfect conductor and no cell of the port has terms
        pec = getattr(wide, f"pec_e{'xyz'[c]}")
        assert not np.intersect1d(at, pec).size
        assert not np.intersect1d(at, cells.get(c, np.zeros(0, np.int64))).size
        # every other cell is what it was
        rest = np.setdiff1d(np.arange(eps_n.size), at)
        np.testing.assert_array_equal(eps_w[rest], eps_n[rest])
        np.testing.assert_array_equal(sig_w[rest], sig_n[rest])
    # inside the board, away from the port: the permittivity at infinite frequency
    inside = np.setdiff1d(np.flatnonzero(np.isclose(_flat(narrow.eps_ez), 4.4)), cells[2])
    assert inside.size
    np.testing.assert_allclose(_flat(wide.eps_ez)[inside], 4.4 - real0 * 4.4 * 0.02, rtol=1e-9)
    # the cells of the port are what they were: its resistor is read out as a conductivity
    left = np.flatnonzero(_flat(wide.sigma_ez))
    assert left.size and np.all(np.isin(left, cells[2]))
    np.testing.assert_array_equal(_flat(wide.eps_ez)[cells[2]], _flat(narrow.eps_ez)[cells[2]])


def test_a_scene_without_the_key_is_untouched(monkeypatch):
    pytest.importorskip("tidy3d")
    from openem.scene import build

    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    sim = sp.build(line()).sim
    mats = object()
    assert build._loss_over_the_band(sim, None, mats, None) is mats


def test_a_foam_keeps_part_of_its_loss_as_a_conductivity(monkeypatch):
    pytest.importorskip("tidy3d")
    foam = {"permittivity": 1.05, "loss_tangent": 0.05}
    narrow = _scene(line(material=foam), monkeypatch)
    wide = _scene(line("wideband", material=foam), monkeypatch)
    share = wideband.held_share(1.05, 0.05, *BAND)
    inside = np.flatnonzero(np.isclose(_flat(narrow.eps_ex), 1.05))
    assert inside.size
    np.testing.assert_allclose(_flat(wide.eps_ex)[inside], 1.0, atol=1e-12)
    np.testing.assert_allclose(_flat(wide.sigma_ex)[inside],
                               (1.0 - share) * _flat(narrow.sigma_ex)[inside], rtol=1e-9)
    for c in "xyz":
        assert _flat(getattr(wide, f"eps_e{c}")).min() >= 1.0 - 1e-12


def test_a_conductivity_of_its_own_stays_a_conductivity(monkeypatch):
    """A material given by a conductivity is not a loss tangent: its cells keep it, also where
    they touch the board."""
    pytest.importorskip("tidy3d")
    extra = {"carbon": {"permittivity": 3.0, "conductivity": 0.4}}
    block = {"name": "block", "shape": "box", "center": [6, 5, 2.6], "size": [6, 4, 2],
             "material": "carbon"}

    def with_block(loss=None):
        d = line(loss, extra=extra)
        return {**d, "objects": d["objects"] + [block]}

    narrow = _scene(with_block(), monkeypatch)
    wide = _scene(with_block("wideband"), monkeypatch)
    w0e0 = 2 * np.pi * MID * cpml.EPSILON_0
    real0 = wideband.real_part(wideband.constant_loss(*BAND), MID)
    sig_n, sig_w = _flat(narrow.sigma_ex), _flat(wide.sigma_ex)
    eps_n, eps_w = _flat(narrow.eps_ex), _flat(wide.eps_ex)
    carbon = np.flatnonzero(np.isclose(eps_n, 3.0) & np.isclose(sig_n, 0.4))
    assert carbon.size
    np.testing.assert_array_equal(sig_w[carbon], sig_n[carbon])
    np.testing.assert_array_equal(eps_w[carbon], eps_n[carbon])
    at = wide.dispersion.cell[wide.dispersion.comp == 0].astype(np.int64)
    assert not np.intersect1d(at, carbon).size
    # everywhere: what left the conductivity went into the terms, and the rest is still there
    moved = (sig_n - sig_w) / w0e0
    assert np.all(moved >= -1e-12)
    np.testing.assert_allclose(eps_n - eps_w, real0 * moved, atol=1e-9)
    # a cell on the face between the two holds some of each
    both = np.flatnonzero((moved > 1e-6) & (sig_w > 1e-3))
    assert both.size


def test_other_dispersive_media_are_refused(monkeypatch):
    td = pytest.importorskip("tidy3d")
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    from openem.ports import ATTRS_KEY
    from openem.scene import from_simulation
    from openem.scene import wideband as scene_wideband

    board = td.Medium(permittivity=4.4, conductivity=3e-8,
                      attrs={ATTRS_KEY: {wideband.TANGENT: 0.02}})
    sim = td.Simulation(
        size=(8e3, 8e3, 8e3), grid_spec=td.GridSpec.uniform(dl=1e3),
        structures=[td.Structure(geometry=td.Box(center=(0, 0, -2e3), size=(4e3, 4e3, 2e3)),
                                 medium=board),
                    td.Structure(geometry=td.Box(center=(0, 0, 2e3), size=(4e3, 4e3, 2e3)),
                                 medium=td.Lorentz(eps_inf=2.0, coeffs=[(1.0, 2e10, 1e9)]))],
        sources=[td.PointDipole(center=(0, 0, 0), polarization="Ez",
                                source_time=td.GaussianPulse(freq0=5.5e9, fwidth=2e9))],
        run_time=1e-10, boundary_spec=td.BoundarySpec.all_sides(td.PML()),
        attrs={ATTRS_KEY: {wideband.BAND: list(BAND)}})
    with pytest.raises(NotImplementedError, match="losses that hold over a band"):
        from_simulation(sim)
    # the mark of a medium alone asks for nothing
    assert scene_wideband.band(sim.updated_copy(attrs={})) is None


# ------------------------------------------------------------ 4. the solvers

def _resonator(loss, tangent=0.05):
    """A short resonator of board: modes at 4 and 8 GHz inside a band from 2 to 10 GHz."""
    return boards.resonator(loss_tangent=tangent, f_min=2.0, f_max=10.0, first=4.0, loss=loss)


def test_a_resonator_of_board_rings_as_its_closed_form_says(monkeypatch, tmp_path):
    """The validation case ``board_q`` on the numpy solver, on a resonator small enough for
    it: the quality factors of its modes with the loss as a conductivity and with the loss
    held over the band, each against the closed form of its model."""
    pytest.importorskip("tidy3d")
    from openem.nb import backend
    from validation import run

    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    result = run.board_q(tmp_path / "q", loss_tangent=0.05, f_min=2.0, f_max=10.0, first=4.0)
    narrow, wide = result["narrowband"], result["wideband"]
    assert len(wide["q"]) == 2 and wide["cells"] == narrow["cells"]
    # the conductivity gives a quality factor that goes with the frequency, 13 and 27 here;
    # with the loss held over the band both modes have that of the loss tangent, near 20
    np.testing.assert_allclose(narrow["q_closed_form"], [13.3, 26.7], rtol=0.01)
    np.testing.assert_allclose(wide["q_closed_form"], [19.9, 19.6], rtol=0.01)
    assert narrow["q_relative_error_max"] < 0.01 and wide["q_relative_error_max"] < 0.01
    assert narrow["fit_misfit_max"] < 0.01 and wide["fit_misfit_max"] < 0.01
    # the grid moves the resonances of the two runs alike: their ratio is the permittivity
    assert result["resonance_ratio_error_max"] < 1e-3
    assert wide["resonance_relative_error_max"] < 0.01


def _ring(sc, engine, steps, **knobs):
    """Fields of ``sc`` after ``steps`` steps on one of the two solvers."""
    import os

    from openem import cpu_solver

    if engine == "cpu":
        return cpu_solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False,
                              return_fields=True).fields
    from openem import solver
    from openem.device import Kernels

    old = {k: os.environ.get(k) for k in knobs}
    os.environ.update(knobs)
    try:
        return solver.run(sc, num_steps=steps, use_shutoff=False, kernels=Kernels(),
                          verbose=False, return_fields=True).fields
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def _close(a, b, tol, what) -> None:
    """The fields ``a`` and ``b`` agree to ``tol`` of the size of the electric and of the
    magnetic field. (The resonator rings in Ez and Hy; its other components are four orders of
    magnitude smaller and hold the rounding of those two, which differs between solvers.)"""
    for family in (("Ex", "Ey", "Ez"), ("Hx", "Hy", "Hz")):
        x, y = (np.concatenate([np.asarray(f[name], dtype=np.float64).reshape(-1)
                                for name in family]) for f in (a, b))
        assert np.linalg.norm(x) > 0.0
        assert np.linalg.norm(x - y) <= tol * np.linalg.norm(x), (what, family)


@pytest.mark.parametrize("description", ["line", "resonator", "narrow band"])
def test_same_answer_as_the_gpu_solver(description, monkeypatch):
    """Both solvers on a line with a port and absorbing layers, on the resonator, and on a
    band narrow enough for two terms, which the GPU steps on a path of its own; then the GPU
    paths that are off by default."""
    pytest.importorskip("tidy3d")
    pytest.importorskip("cupy")
    d = {"line": line("wideband"), "resonator": _resonator("wideband"),
         "narrow band": {**_resonator("wideband"),
                         "frequency": {"min": 4, "max": 6, "unit": "GHz", "points": 3}}}
    sc = _scene(d[description], monkeypatch)
    count = int(np.diff(sc.dispersion.pole_ofs)[0])
    assert count == (2 if description == "narrow band" else 3)
    steps = 600
    cpu = _ring(sc, "cpu", steps)
    gpu = _ring(sc, "gpu", steps)
    assert np.linalg.norm(np.asarray(gpu["Ez"])) > 0.0
    _close(gpu, cpu, 1e-4, "gpu against cpu")
    # the loss is in the run: without the terms the fields differ by far more than rounding
    bare = _ring(dataclasses.replace(sc, dispersion=None), "gpu", steps)
    a, b = np.asarray(gpu["Ez"], dtype=np.float64), np.asarray(bare["Ez"], dtype=np.float64)
    assert np.linalg.norm(a - b) > 1e-2 * np.linalg.norm(a)
    for knobs in ({"OPENEM_ADE_FUSE": "1"}, {"OPENEM_HE_FUSE": "1"}, {"OPENEM_LEAN": "1"},
                  {"OPENEM_DISP_P2": "0"}, {"OPENEM_CACB_LUT": "0"}):
        _close(_ring(sc, "gpu", steps, **knobs), gpu, 1e-5, knobs)


# ------------------------------------------------------------ 5. conductors over a band

COPPER = {"conductivity": 5.8e7, "thickness": 0.035}
#: 24 times the surface resistance of copper, in a foil that is thick against its skin depth
POOR = {"conductivity": 1e5, "thickness": 0.2}
#: a film of a thousand ohm per square: 0.05 um of a metal that is hardly one
FILM = {"conductivity": 2e4, "thickness": 0.00005}
DT = 1.9e-13
TONES = np.array([1e9, 3e9, 5.5e9, 10e9])


def _table(sigma=190.0, ohm=5e-6):
    """A loss table of one H component and one edge, with the terms of the band."""
    from openem.model import SurfaceLoss

    terms = wideband.inverse_root(*BAND, tolerance=wideband.SURFACE_TOLERANCE)
    return SurfaceLoss(comp=np.array([0]), cell=np.array([0]), sigma=np.array([sigma]),
                       edge_comp=np.array([2]), edge_cell=np.array([1]),
                       edge_ohm=np.array([ohm]), rates=terms.rates, weights=terms.weights,
                       omega=2 * np.pi * MID)


def _amplitude(samples, w, t) -> np.ndarray:
    """``a`` of ``Re(a exp(j w t))`` in the second half of ``samples``, one column per tone.
    What the start of the tone left behind, which drifts slowly, is fitted beside it."""
    half = slice(samples.shape[0] // 2, None)
    drift = (t[half] - t[half].mean()) / np.ptp(t[half])
    out = []
    for n, wn in enumerate(w):
        basis = np.stack([np.cos(wn * t[half]), -np.sin(wn * t[half]),
                          np.ones_like(drift), drift, drift ** 2], axis=1)
        re, im = np.linalg.lstsq(basis, samples[half, n], rcond=None)[0][:2]
        out.append(re + 1j * im)
    return np.array(out)


def test_a_table_with_terms_names_its_frequency():
    from openem.model import SurfaceLoss

    plain = SurfaceLoss(comp=np.array([0]), cell=np.array([0]), sigma=np.array([190.0]))
    assert not plain.wide and _table().wide
    terms = wideband.inverse_root(*BAND)
    with pytest.raises(ValueError, match="the frequency at which the table holds"):
        dataclasses.replace(plain, rates=terms.rates, weights=terms.weights)
    with pytest.raises(ValueError, match="a rate and a weight"):
        dataclasses.replace(plain, rates=terms.rates, weights=terms.weights[:-1], omega=1.0)
    # a decade takes six terms at the tolerance of a surface
    assert len(_table().rates) == 6


def test_the_h_next_to_a_face_sees_the_surface_impedance():
    """The step of ``surface_wide_h`` on one H component driven by a curl at four tones: the
    magnetization it carries is that of ``sigma (1 + j) sqrt(f / f0)``."""
    loss = _table()
    am1, b, scale, total = loss.h_terms(DT)
    assert total == pytest.approx(b.sum(), rel=1e-12)
    g = scale[0] * total
    w = 2 * np.pi * TONES
    steps = 40000
    h = np.zeros(TONES.size)
    m = np.zeros((TONES.size, am1.size))
    record = np.zeros((steps, TONES.size))
    for n in range(steps):
        star = h + np.cos(w * n * DT)                 # what the curl of E at n dt adds
        new = star - (g * (star + h) + m @ am1) / (1.0 + g)
        m += m * am1 + scale[0] * b * (new + h)[:, None]
        h = new
        record[n] = h
    got = _amplitude(record, w, (np.arange(steps) + 0.5) * DT)
    # without the terms H' - H is the curl: an amplitude of 1 / (2 j sin(w dt / 2))
    chi = 1.0 / (2j * np.sin(0.5 * w * DT)) / got - 1.0
    z = 1j * w * cpml.MU_0 * chi
    want = loss.sigma[0] * (1 + 1j) * np.sqrt(TONES / MID)
    np.testing.assert_allclose(z.real, want.real, rtol=4e-3)
    np.testing.assert_allclose(z.imag, want.imag, rtol=4e-3)
    # no faster than a resistance that stays would be wrong by: 135 % at 1 GHz
    assert abs(want.real[0] / loss.sigma[0] - 1.0) > 0.5


def _edge(loss, count, q):
    """``step(current)``: the step of ``surface_wide_e`` on ``count`` edges like the one of
    ``loss`` that do not see each other, from their currents to their E. ``q`` is twice the
    resistance the conductor has within one step, over what the permittivity at the edge
    takes: 1e-3 for copper foil."""
    am1, d, now, scale, _ = loss.edge_terms(DT, np.ones(1))
    r = scale[0] * now
    psi = np.zeros((count, am1.size))
    state = {name: np.zeros(count) for name in ("taken", "e")}

    def step(current):
        memory = scale[0] * (psi @ (1.0 + am1) + d.sum() * state["taken"])
        new = ((q - 1.0) * state["e"] + 2.0 * (r * current - memory)) / (q + 1.0)
        taken = (0.5 * (new + state["e"]) + memory) / r
        psi[...] += psi * am1 + d * (taken + state["taken"])[:, None]
        state.update(taken=taken, e=new)
        return new

    return step


def test_an_edge_on_a_rim_sees_the_same_impedance():
    """The step of ``surface_wide_e`` on one edge of a metal whose current runs at four tones:
    its E is that of ``edge_ohm (1 + j) sqrt(f / f0)`` on the current. The current is at
    n + 1/2 and the conductor holds the mean of the E at n and at n + 1, which is that E at
    n + 1/2."""
    loss = _table()
    step = _edge(loss, TONES.size, q=1e-3)
    w = 2 * np.pi * TONES
    steps = 40000
    record = np.zeros((steps + 1, TONES.size))
    for n in range(steps):
        record[n + 1] = step(np.cos(w * (n + 0.5) * DT))
    mean = 0.5 * (record[1:] + record[:-1])
    z = _amplitude(mean, w, (np.arange(steps) + 0.5) * DT)
    want = loss.edge_ohm[0] * (1 + 1j) * np.sqrt(TONES / MID)
    np.testing.assert_allclose(z.real, want.real, rtol=4e-3)
    np.testing.assert_allclose(z.imag, want.imag, rtol=4e-3)


def test_the_terms_of_an_edge_of_a_scene():
    """``q`` of an edge: twice its resistance within one step over ``dt / (eps0 eps)``."""
    from openem import cpml

    loss = _table()
    am1, d, now, scale, q = loss.edge_terms(DT, np.array([2.7]))
    assert scale[0] == pytest.approx(loss.edge_ohm[0] * np.sqrt(2.0 / loss.omega))
    assert now == pytest.approx(loss.weights.sum() - d.sum()) and now > 0
    assert q[0] == pytest.approx(2.0 * scale[0] * now * 2.7 * cpml.EPSILON_0 / DT)


@pytest.mark.parametrize("q", [1e-3, 0.1, 1.0, 30.0, 1e4])
def test_the_step_of_an_edge_is_stable_whatever_its_resistance(q):
    """An edge left alone with a current that is switched on at once: each H step its E takes
    ``back * E`` off the current, as the four H components around it do, at the largest time
    step a grid allows (``back * cb0 = 4 / 3``). From copper (``q`` of 1e-3) to an edge that
    hardly conducts, the size of what rings never grows: the step is the trapezoidal rule on
    a branch that only loses."""
    loss = _table()
    am1, d, now, scale, _ = loss.edge_terms(DT, np.ones(1))
    cb0 = 2.0 * scale[0] * now / q
    back = (4.0 / 3.0) / cb0
    step = _edge(loss, 1, q)
    current, peaks = np.ones(1), []
    for _ in range(20):
        peak = 0.0
        for _ in range(500):
            current = current - back * step(current)
            peak = max(peak, abs(current[0]))
        peaks.append(peak)
    assert np.isfinite(peaks).all() and max(peaks) < 1.5
    assert max(peaks[10:]) <= max(peaks[:10]) * (1 + 1e-9)


def test_the_closed_form_of_a_resonator_of_two_plates():
    """A gap of 1.6 mm between plates of 1e5 S/m: the quality factor is the gap over the skin
    depth where the resistance follows the frequency, and goes with the frequency where it
    stays what it is at the middle of the band; the reactance lowers the resonance."""
    length, gap, sigma = 0.1362693, 1.6e-3, 1e5
    for mode in (1, 5, 9):
        f, q = conductors.plate_resonance(mode, length, gap, sigma, *BAND, "wideband")
        depth = np.sqrt(1.0 / (np.pi * f * conductors.MU0 * sigma))
        assert q == pytest.approx(gap / depth, rel=0.03)
        assert f / (mode * conductors.C0 / (2 * length)) == pytest.approx(1 - 0.5 / q, rel=2e-3)
        f, q = conductors.plate_resonance(mode, length, gap, sigma, *BAND)
        rs = float(conductors.surface_resistance(sigma, MID))
        assert q == pytest.approx(np.pi * f * conductors.MU0 * gap / rs, rel=2e-3)
        assert f == pytest.approx(mode * conductors.C0 / (2 * length), rel=2e-3)


def test_what_the_builder_says_about_a_metal():
    pytest.importorskip("tidy3d")
    said = sp.build(line(strip=COPPER))
    assert any("lose power with the surface resistance of the middle of the band" in w
               and "Away from the middle the loss is off" in w for w in said.warnings)

    said = sp.build(line("wideband", strip=COPPER))
    note = [n for n in said.notes if "surface impedance of the metal over the band" in n]
    assert len(note) == 1 and "from 8.25 milliohm per square at 1 GHz to 26.1 at 10 GHz" in note[0]
    assert not any("Away from the middle" in w for w in said.warnings)

    # a foil of 35 um is 17 skin depths of copper at 1 GHz; one of 3 um is 1.4
    thin = sp.build(line("wideband", strip={"conductivity": 5.8e7, "thickness": 0.003}))
    assert any("Over the band it still goes as the square root of the frequency" in w
               for w in thin.warnings)


def test_the_table_of_a_scene_follows_the_band(monkeypatch):
    """The faces and the rim of a strip of copper foil: with the key the table has the terms
    of the band and the resistances of its middle, which are those of the scene without the
    key; and it comes back from a scene file as it went in."""
    pytest.importorskip("tidy3d")
    narrow = _scene(line(strip=COPPER), monkeypatch).surface_loss
    sc = _scene(line("wideband", strip=COPPER), monkeypatch)
    wide = sc.surface_loss
    assert not narrow.wide and narrow.rates.size == 0 and narrow.omega == 0.0
    assert wide.wide and wide.n_entry > 0 and wide.n_edge > 0
    terms = wideband.inverse_root(*BAND, tolerance=wideband.SURFACE_TOLERANCE)
    np.testing.assert_array_equal(wide.rates, terms.rates)
    np.testing.assert_array_equal(wide.weights, terms.weights)
    assert wide.omega == pytest.approx(2 * np.pi * MID, rel=1e-12)
    for name in ("comp", "cell", "sigma", "edge_comp", "edge_cell", "edge_ohm"):
        np.testing.assert_array_equal(getattr(wide, name), getattr(narrow, name))


def test_a_scene_file_keeps_the_terms(monkeypatch, tmp_path):
    pytest.importorskip("tidy3d")
    from openem import serialize

    sc = _scene(line("wideband", strip=COPPER), monkeypatch)
    back = serialize.load(serialize.save(sc, tmp_path / "s.npz")).surface_loss
    for name in ("comp", "cell", "sigma", "edge_comp", "edge_cell", "edge_ohm", "rates",
                 "weights"):
        np.testing.assert_array_equal(getattr(back, name), getattr(sc.surface_loss, name))
    assert back.omega == sc.surface_loss.omega and back.wide


def _plates(loss):
    """A short resonator of two plates of a poor metal: modes at 4 and 8 GHz."""
    return conductors.plates(1e4, f_min=2.0, f_max=10.0, first=4.0, loss=loss)


def test_a_resonator_of_two_plates_rings_as_its_closed_form_says(monkeypatch, tmp_path):
    """The validation case ``plate_q`` on the numpy solver, on a resonator small enough for
    it: the quality factors of its modes with the surface resistance of the middle of the band
    and with the surface impedance over the band, each against the closed form of its model."""
    pytest.importorskip("tidy3d")
    from openem.nb import backend
    from validation import run

    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    result = run.plate_q(tmp_path / "q", conductivity=1e4, f_min=2.0, f_max=10.0, first=4.0)
    narrow, wide = result["narrowband"], result["wideband"]
    assert len(wide["q"]) == 2 and wide["cells"] == narrow["cells"]
    # a resistance that stays gives a quality factor that goes with the frequency; with the
    # impedance of each frequency it goes as the square root
    assert narrow["q_closed_form"][1] / narrow["q_closed_form"][0] == pytest.approx(2.0, rel=0.02)
    assert wide["q_closed_form"][1] / wide["q_closed_form"][0] == pytest.approx(2 ** 0.5,
                                                                              rel=0.03)
    assert narrow["q_relative_error_max"] < 0.01 and wide["q_relative_error_max"] < 0.01
    assert narrow["fit_misfit_max"] < 0.01 and wide["fit_misfit_max"] < 0.01
    # the reactance of the plates lowers the resonances: 2.5 % and 1.7 % here
    assert result["resonance_ratio"][0] < 0.98 and result["resonance_ratio"][1] < 0.99
    assert result["resonance_ratio_error_max"] < 1e-3


def test_a_film_that_hardly_conducts_stays_finite(monkeypatch):
    """A line whose strip is a film of a thousand ohm per square: its rim edges conduct so
    little that most of their current charges the permittivity at the edge (``q`` of 60), where
    a step that left that out would run away. The run stays finite and the field dies out."""
    pytest.importorskip("tidy3d")
    sc = _scene(line("wideband", {"permittivity": 4.4}, strip=FILM), monkeypatch)
    loss = sc.surface_loss
    q = loss.edge_terms(sc.dt, sc.rim_eps())[-1]
    assert loss.n_edge > 0 and q.min() > 30
    sizes = [np.linalg.norm(np.asarray(_ring(sc, "cpu", steps)["Ez"], dtype=np.float64))
             for steps in (1500, 3000)]
    assert np.isfinite(sizes).all() and 0 < sizes[1] < sizes[0]


@pytest.mark.parametrize("description", ["foil", "film", "plates"])
def test_conductors_give_the_same_answer_on_the_gpu_solver(description, monkeypatch):
    """Both solvers on a line whose strip is a foil of a poor metal (faces and rim), on the
    same line with a film that hardly conducts, and on the resonator of two plates; then the
    GPU paths that are off by default, and the step launched kernel by kernel."""
    pytest.importorskip("tidy3d")
    pytest.importorskip("cupy")
    d = {"foil": line("wideband", {"permittivity": 4.4}, strip=POOR),
         "film": line("wideband", {"permittivity": 4.4}, strip=FILM),
         "plates": _plates("wideband")}
    sc = _scene(d[description], monkeypatch)
    assert sc.surface_loss.wide and sc.dispersion is None
    assert (sc.surface_loss.n_edge > 0) == (description != "plates")
    steps = 600
    cpu = _ring(sc, "cpu", steps)
    gpu = _ring(sc, "gpu", steps)
    # (the film holds charge, so its H is small against the rounding of what E went through)
    _close(gpu, cpu, 3e-4 if description == "film" else 1e-4, "gpu against cpu")
    # the loss is in the run: with perfect conductors the fields differ by far more
    bare = _ring(dataclasses.replace(sc, surface_loss=None), "gpu", steps)
    a, b = np.asarray(gpu["Ez"], dtype=np.float64), np.asarray(bare["Ez"], dtype=np.float64)
    assert np.linalg.norm(a - b) > 1e-3 * np.linalg.norm(a)
    for knobs in ({"OPENEM_HE_FUSE": "1"}, {"OPENEM_LEAN": "1"}, {"OPENEM_CACB_LUT": "0"},
                  {"OPENEM_NO_GRAPH": "1"}):
        _close(_ring(sc, "gpu", steps, **knobs), gpu, 1e-5, knobs)
