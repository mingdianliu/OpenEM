# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Dispersive media whose poles vary in space: every cell has poles of its own."""
import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

import openem  # noqa: E402
from openem import cpml, em, scene  # noqa: E402

td.config.logging.level = "ERROR"
F0 = 2.5e14
FREQS = np.array([2.0e14, 2.5e14, 3.0e14])
X = np.array([-0.3, 0.3])


@pytest.fixture(autouse=True)
def _own_averaging(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))


def data(low, high=None, lib=td):
    """``low`` for x < 0 and ``high`` for x > 0."""
    values = np.array([low, low if high is None else high])[:, None, None] * np.ones((2, 2, 2))
    return lib.SpatialDataArray(values, coords={"x": X, "y": X, "z": X})


#: The two halves of a medium in every model: ``(uniform class, custom class, the numbers of both)``.
MODELS = {
    "Drude": (dict(eps_inf=(2.0, 3.0), coeffs=[((6e14, 7e14), (3e13, 6e13))]), "coeffs"),
    "Debye": (dict(eps_inf=(2.0, 2.5), coeffs=[((1.5, 0.5), (2e-15, 4e-15))]), "coeffs"),
    "Sellmeier": (dict(coeffs=[((1.1, 0.7), (0.05, 0.08)), ((0.3, 0.6), (0.01, 0.02))]), "coeffs"),
    "Lorentz": (dict(eps_inf=(2.0, 3.0), coeffs=[((1.5, 1.0), (5e14, 6e14), (4e13, 2e13))]), "coeffs"),
    "PoleResidue": (dict(eps_inf=(2.0, 3.0), poles=[((-1e14 - 3e15j, -2e14 - 4e15j),
                                                     (2e15j + 1e14, 3e15j))]), "poles"),
}


def halves(name, lib=td):
    """The medium that varies, and the two uniform ones it is made of."""
    numbers, rows = MODELS[name]
    eps_inf = numbers.get("eps_inf")
    custom = {rows: [tuple(data(*pair, lib=lib) for pair in row) for row in numbers[rows]]}
    if eps_inf:
        custom["eps_inf"] = data(*eps_inf, lib=lib)
    out = [getattr(lib, f"Custom{name}")(**custom)]
    for side in range(2):
        plain = {rows: [tuple(pair[side] for pair in row) for row in numbers[rows]]}
        if eps_inf:
            plain["eps_inf"] = eps_inf[side]
        out.append(getattr(lib, name)(**plain))
    return out


def simulation(structures, lib=td, **kw):
    settings = dict(
        size=(1.2, 1.2, 1.2), run_time=4e-14, structures=structures, subpixel=False,
        grid_spec=lib.GridSpec.uniform(dl=0.05),
        boundary_spec=lib.BoundarySpec.all_sides(lib.PML()),
        sources=[lib.PointDipole(center=(0.02, 0.03, 0.45), polarization="Ey",
                                source_time=lib.GaussianPulse(freq0=F0, fwidth=6e13))],
        monitors=[lib.FieldTimeMonitor(name="t", center=(-0.1, 0.05, -0.45), size=(0, 0, 0),
                                      interval=1)])
    return lib.Simulation(**{**settings, **kw})


def box(low, high, medium, lib=td):
    return lib.Structure(geometry=lib.Box.from_bounds(low, high), medium=medium)


def permittivity(sc, comp, dt, freq):
    """The permittivity that the update of a component has at ``freq``, from the tables."""
    key = "e" + "xyz"[comp]
    w = 2 * np.pi * freq
    eps = np.array(getattr(sc, f"eps_{key}"), dtype=np.complex128)
    sigma = getattr(sc, f"sigma_{key}")
    if sigma is not None:
        eps += 1j * sigma / (w * cpml.EPSILON_0)
    d = sc.dispersion
    z = np.exp(-1j * w * dt)
    count = np.diff(d.pole_ofs)
    row = np.repeat(np.arange(d.comp.size), count)
    # P^{n+1} - P^n = (A-1) P^n + B (E^{n+1} + E^n), with E ~ z^n; the field is the real part
    terms = d.b * (z + 1.0) / (z - 1.0 - d.am1) + np.conj(d.b) * (z + 1.0) / (z - 1.0 - np.conj(d.am1))
    total = np.bincount(row, terms.real, d.comp.size) + 1j * np.bincount(row, terms.imag, d.comp.size)
    mine = d.comp == comp
    eps.reshape(-1)[d.cell[mine]] += total[mine]
    return eps


@pytest.mark.parametrize("lib", [td, em], ids=["td", "em"])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_cell_has_the_poles_of_its_place(name, lib):
    """A block whose halves are two media is the same scene whether it is one medium with data or
    two uniform ones side by side."""
    custom, left, right = halves(name, lib)
    lo, hi = (-0.31, -0.31, -0.31), (0.31, 0.31, 0.31)
    one = scene.from_simulation(simulation([box(lo, hi, custom, lib)], lib))
    two = scene.from_simulation(simulation([box(lo, hi, left, lib),
                                            box((0.001, *lo[1:]), hi, right, lib)], lib))
    for comp in range(3):
        for f in FREQS:
            a, b = (permittivity(sc, comp, sc.dt, f) for sc in (one, two))
            np.testing.assert_allclose(a, b, rtol=1e-9)
        assert np.ptp(a.real) > 0.5


def test_straight_lines_between_the_data():
    """With ``interp_method="linear"`` the numbers of the pole pairs lie on lines."""
    medium = td.CustomPoleResidue(eps_inf=data(2.0, 4.0), interp_method="linear",
                                  poles=[(data(-1e14 - 3e15j, -2e14 - 5e15j), data(1e15j, 3e15j))])
    sc = scene.from_simulation(simulation([box((-0.31,) * 3, (0.31,) * 3, medium)]))
    x = 0.5 * (sc.grid.axes[0].edges[1:] + sc.grid.axes[0].edges[:-1]) * 1e6
    i = int(np.argmin(np.abs(x - 0.12)))
    t = (x[i] + 0.3) / 0.6
    plain = td.PoleResidue(eps_inf=2 + 2 * t, poles=[(-1e14 * (1 + t) - 1j * (3e15 + 2e15 * t),
                                                      1j * (1e15 + 2e15 * t))])
    for f in FREQS:
        got = permittivity(sc, 0, sc.dt, f)[i, sc.shape[1] // 2, sc.shape[2] // 2]
        same = scene.from_simulation(simulation([box((-0.31,) * 3, (0.31,) * 3, plain)]))
        want = permittivity(same, 0, sc.dt, f)[i, sc.shape[1] // 2, sc.shape[2] // 2]
        assert got == pytest.approx(want, rel=1e-9)


def test_beside_other_media_and_an_averaged_surface():
    """Next to a slab whose surface is averaged and a second dispersive medium, the block keeps its
    own poles and the slab what it has alone."""
    custom, left, _ = halves("Drude")
    slab = box((-9, -9, -0.52), (9, 9, -0.42), td.Medium(permittivity=6.0))
    glass = box((-9, -9, 0.37), (9, 9, 0.53), td.Sellmeier(coeffs=[(1.1, 0.01)]))
    sims = [simulation(s, subpixel=True) for s in
            ([slab, glass], [slab, glass, box((-0.31,) * 3, (0.31,) * 3, custom)],
             [slab, glass, box((-0.31,) * 3, (0.31,) * 3, left)])]
    alone, graded, plain = (scene.from_simulation(s) for s in sims)
    for comp in range(3):
        a, b, c = (permittivity(sc, comp, sc.dt, F0) for sc in (alone, graded, plain))
        outside = np.abs(b - a) < 1e-9
        assert ((a[outside].real > 1.01) & (a[outside].real < 5.99)).any()
        lines = sims[0].grid[f"E{'xyz'[comp]}"]
        x, y, z = np.meshgrid(lines.x, lines.y, lines.z, indexing="ij")
        deep = (np.abs(x) < 0.25) & (np.abs(y) < 0.25) & (np.abs(z) < 0.25)
        assert not outside[deep].any()
        np.testing.assert_allclose(b[deep & (x < -0.01)], c[deep & (x < -0.01)], rtol=1e-9)
        np.testing.assert_array_equal(a[np.abs(z) > 0.33], b[np.abs(z) > 0.33])


@pytest.mark.parametrize("name", ["Drude", "PoleResidue"])
def test_the_field_is_that_of_two_media(name, monkeypatch):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    custom, left, right = halves(name)
    lo, hi = (-0.31, -0.31, -0.31), (0.31, 0.31, 0.31)
    a, b = (np.asarray(openem.run(simulation(s))["t"].Ey).ravel() for s in
            ([box(lo, hi, custom)], [box(lo, hi, left), box((0.001, *lo[1:]), hi, right)]))
    assert np.abs(a - b).max() < 1e-5 * np.abs(b).max()


def test_gpu_solver():
    pytest.importorskip("cupy")
    from openem import cpu_solver, solver
    custom, *_ = halves("Lorentz")
    sc = scene.from_simulation(simulation([box((-0.31,) * 3, (0.31,) * 3, custom)]))
    fields = [run(sc, num_steps=150, use_shutoff=False, verbose=False, return_fields=True).fields
              for run in (solver.run, cpu_solver.run)]
    top = max(np.abs(v).max() for k, v in fields[1].items() if k[0] == "E")
    for c in ("Ex", "Ey", "Ez"):
        assert np.abs(np.asarray(fields[0][c]) - fields[1][c]).max() < 2e-6 * top
