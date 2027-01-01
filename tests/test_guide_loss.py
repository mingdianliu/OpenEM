# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The attenuation of guided modes by lossy walls and media, against closed forms.

The guides are those of the textbooks (D. M. Pozar, Microwave Engineering, chapters 2 and 3): a rectangular
one, a coaxial line, and two plates. ``R`` is the surface resistance of the walls, ``eta`` the impedance of
the medium, ``k`` its wave number and ``b`` the phase constant of the mode.
"""
import numpy as np
import pytest

from openem import em, rf, spec
from openem.nb import backend

C0, ETA0, MU0 = em.C_0 * 1e-6, 376.730313668, 4e-7 * np.pi
A, B = 22860.0, 10160.0                                                    # WR-90, um
COPPER = em.LossyMetalMedium(conductivity=58.0, frequency_range=(5e9, 15e9))


def _resistance(freq, conductivity=5.8e7):
    return np.sqrt(np.pi * freq * MU0 / conductivity)


def _solve(structures, size, step, freqs, num_modes=1, normal=2, conformal=False, medium=None, **more):
    """The modes of a cross-section of ``size`` (um) around the origin, normal to an axis."""
    turn = [1, 2, 0] if normal == 0 else [2, 0, 1] if normal == 1 else [0, 1, 2]
    spans = [size[0], size[1], 20 * step]
    sim = em.Simulation(
        size=tuple(spans[turn.index(a)] for a in range(3)), structures=structures, run_time=1e-12,
        medium=medium or em.Medium(), grid_spec=em.GridSpec.uniform(dl=step),
        boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary()),
        subpixel=em.SubpixelSpec(lossy_metal=em.SurfaceImpedance(timestep_reduction=0.3 * conformal)),
        attrs={"openem": {"conformal": conformal}}, **more)
    flat = tuple(0 if a == normal else em.inf for a in range(3))
    return em.ModeSolver(simulation=sim, plane=em.Box(center=(0, 0, 0), size=flat), freqs=list(freqs),
                         mode_spec=em.ModeSpec(num_modes=num_modes)).solve()


def _block(hollow, medium=COPPER):
    """A block of metal with an opening in it."""
    return [em.Structure(geometry=em.Box(size=(em.inf, em.inf, em.inf)), medium=medium), *hollow]


def _hollow(medium=None, size=(A, B, em.inf)):
    return em.Structure(geometry=em.Box(size=size), medium=medium or em.Medium())


def _te(m, n, freq, resistance, eps=1.0):
    """``alpha`` in 1/m of TE10, TE20 or TE01 by the walls, for the sides A and B."""
    wide, high = (A * 1e-6 / m, B * 1e-6) if m else (B * 1e-6 / n, A * 1e-6)   # the cell of the pattern
    k, eta = 2 * np.pi * freq * np.sqrt(eps) / C0, ETA0 / np.sqrt(eps)
    b = np.sqrt(k ** 2 - (np.pi / wide) ** 2)
    both = 2 * high * np.pi ** 2 / (m or n) + wide ** 3 * k ** 2
    return resistance * both / (wide ** 3 * high * b * k * eta)


@pytest.mark.parametrize("symmetry", [(0, 0, 0), (1, -1, 0)])
def test_the_first_mode_of_a_rectangular_guide(symmetry):
    """Copper walls and a filling with a loss, over the band: both parts, second order in the cell."""
    freqs, eps, tangent = np.array([8e9, 10e9, 14e9]), 1.5, 2e-4
    k = 2 * np.pi * freqs * np.sqrt(eps) / C0
    walls = _te(1, 0, freqs, _resistance(freqs), eps)
    filling = k ** 2 * tangent / (2 * np.sqrt(k ** 2 - (np.pi / A * 1e6) ** 2))
    off = []
    for cells in (18, 36):
        fill = em.Medium(permittivity=eps, conductivity=2 * np.pi * 10e9 * em.EPSILON_0 * eps * tangent)
        data = _solve(_block([_hollow(fill)]), (A + 8 * A / cells, B + 8 * A / cells), A / cells, freqs,
                      symmetry=symmetry)
        got = data.attenuation.values[:, 0]
        part = 2 * np.pi * freqs / C0 * data.k_eff.values[:, 0]
        assert np.allclose(part * freqs / 10e9, filling, rtol=0.01)      # a conductivity: tangent ~ 1 / f
        off.append((got - part) / walls - 1)
    assert np.max(np.abs(off[1])) < 0.01 and np.max(np.abs(off[1])) < 0.5 * np.max(np.abs(off[0]))


def test_higher_modes_of_a_guide_along_every_axis():
    """TE20 has no current where the field of its two halves meets, and TE01 is that of the other side."""
    freq, d = 15.8e9, A / 36                                             # below TE11 and TM11
    want = np.array([_te(m, n, freq, _resistance(freq)) for m, n in ((1, 0), (2, 0), (0, 1))])
    found = []
    for normal in range(3):
        size = [em.inf] * 3
        size[(normal + 1) % 3], size[(normal + 2) % 3] = A, B
        data = _solve(_block([_hollow(size=tuple(size))]), (A + 8 * d, B + 8 * d), d, [freq], 3, normal)
        found.append(data.attenuation.values[0])
    assert np.allclose(found[2], want, rtol=0.025)
    assert np.allclose(found[0], found[2], rtol=1e-6) and np.allclose(found[1], found[2], rtol=1e-6)


@pytest.mark.parametrize("conformal, step, near", [(False, 100, 0.05), (True, 200, 0.01), (True, 100, 0.003)])
def test_a_round_cable(conformal, step, near):
    """``R / (2 eta ln(b / a)) (1 / a + 1 / b)``, with walls in steps and with walls that cut the cells. The
    two conductors are of different metals, whose losses add up."""
    a, b, eps, freqs = 1000.0, 3000.0, 2.25, np.array([1e9, 10e9])
    steel = em.LossyMetalMedium(conductivity=1.45, frequency_range=(5e9, 15e9))

    def rod(radius, medium):
        return em.Structure(geometry=em.Cylinder(radius=radius, length=em.inf, axis=2, center=(0, 0, 0)),
                            medium=medium)
    size = (2 * b + 8 * step, 2 * b + 8 * step)
    data = _solve(_block([rod(b, em.Medium(permittivity=eps)), rod(a, steel)]), size, step, freqs,
                  conformal=conformal)
    want = np.sqrt(eps) / (2 * ETA0 * np.log(b / a)) * 1e6 * (
        _resistance(freqs, 1.45e6) / a + _resistance(freqs) / b)
    assert np.allclose(data.attenuation.values[:, 0], want, rtol=near)


@pytest.mark.parametrize("cells", [1, 4])
def test_two_plates(cells):
    """``R / (eta d)`` of the wave between two plates, on a plane with a single cell along them."""
    d, freq = 100.0, 10e9
    eta = ETA0 / 2
    between = _hollow(em.Medium(permittivity=4.0), (em.inf, cells * d, em.inf))
    sim = em.Simulation(
        size=(2000.0, (cells + 2) * d, 0), run_time=1e-12, grid_spec=em.GridSpec.uniform(dl=d),
        structures=_block([between]),
        boundary_spec=em.BoundarySpec(x=em.Boundary.pml(), y=em.Boundary.pec(), z=em.Boundary.periodic()))
    solver = em.ModeSolver(simulation=sim, plane=em.Box(center=(0, 0, 0), size=(0, em.inf, em.inf)),
                           freqs=[freq], mode_spec=em.ModeSpec(num_modes=1))
    got = solver.solve().attenuation.values[0, 0]
    assert got == pytest.approx(_resistance(freq) / (eta * cells * d * 1e-6), rel=1e-6)


def test_where_there_is_none():
    """Perfect walls lose nothing; a guide that bends, or whose walls end at the plane, has no number."""
    d = A / 18
    size = (A + 8 * d, B + 8 * d)
    perfect = _solve(_block([_hollow()], em.PEC), size, d, [10e9])
    assert np.allclose(perfect.attenuation.values, 0, atol=1e-9)
    plug = em.Structure(geometry=em.Box.from_bounds((-A, -B, 0.7 * d), (A, B, 30 * A)), medium=COPPER)
    assert _solve(_block([_hollow(), plug]), size, d, [10e9]).attenuation is None
    sim = em.Simulation(size=(*size, 20 * d), structures=_block([_hollow()]), run_time=1e-12,
                        grid_spec=em.GridSpec.uniform(dl=d))
    plane = em.Box(center=(0, 0, 0), size=(em.inf, em.inf, 0))
    bent = em.ModeSolver(simulation=sim, plane=plane, freqs=[10e9],
                         mode_spec=em.ModeSpec(num_modes=1, bend_radius=10 * A, bend_axis=1)).solve()
    assert bent.attenuation is None and abs(bent.n_eff.values[0, 0] / perfect.n_eff.values[0, 0] - 1) < 0.01


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
@pytest.mark.parametrize("line", ["guide", "foil"])
def test_a_run_loses_what_the_mode_says(engine, line, tmp_path, monkeypatch):
    """Two wave ports 40 mm apart on a guide with poor walls and on a microstrip line of foil: what is lost
    between them is the attenuation of the mode, at the frequency whose surface resistance the run takes."""
    if engine == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", engine)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    long, apart = 400, 40
    if line == "guide":
        size, middle, step = (25.4, 12.7), 10, {"hollow": 1.27}
        objects = [("walls", [40, 30, long], 0, "metal"), ("hollow", [22.86, 10.16, long], 0, "air")]
    else:
        size, middle, step = (12, 8), 4.5, {"board": 0.2, "strip": 0.2}
        objects = [("ground", [12, 0, long], -0.4, "foil"), ("board", [12, 0.8, long], 0, "board"),
                   ("strip", [2.4, 0, long], 0.4, "foil")]
    built = spec.build({
        "unit": "mm", "frequency": {"min": 0.8 * middle, "max": 1.2 * middle, "unit": "GHz", "points": 3},
        "materials": {"metal": {"conductivity": 5.8e4}, "foil": {"conductivity": 5.8e5, "thickness": 0.035},
                      "board": {"permittivity": 2.2}},
        "objects": [{"name": name, "shape": "box", "center": [0, y, 0], "size": box, "material": medium}
                    for name, box, y, medium in objects],
        "ports": [{"name": name, "type": "wave", "center": [0, 0, z], "size": [*size, 0], "direction": way}
                  for name, z, way in (("1", -apart / 2, "+"), ("2", apart / 2, "-"))],
        "domain": {"center": [0, 0, 0], "size": [*size, apart]}, "run": {"shutoff": 1e-7},
        "boundaries": {"x": "pec", "y": "pec", "z": "pml"},
        "mesh": {"cells_per_wavelength": 20, "max_step": step}})
    assert any("dB per metre" in note for note in built.notes)
    data = rf.solve(built.sim, built.ports, built.freqs, drive="1", verbose=False)
    lost = -np.log(np.abs(data.s_param("2", "1"))) / (apart * 1e-3)
    assert data.attenuation("1")[1] == pytest.approx(lost[1], rel=0.01)
    back = rf.load(data.save(tmp_path / "ports.npz"))
    assert np.array_equal(back.attenuation("2"), data.attenuation("2"))
