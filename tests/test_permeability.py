# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Media with a permeability against closed forms: layers, a half space, spheres, a filled cavity and a
filled coaxial line, on both solvers."""
import numpy as np
import pytest

import openem
from openem import em, resonance
from openem.scene import from_simulation

F0 = em.C_0                                                        # a wavelength of 1 um
K0 = 2 * np.pi
#: The two cells at which a layer is taken: the solver on the CPU takes longer
CELLS = {"gpu": (0.02, 0.01), "cpu": (0.04, 0.02)}


@pytest.fixture(params=["cpu", "gpu"])
def engine(request, tmp_path, monkeypatch):
    """The solver a test runs on, and a working directory of its own."""
    from openem.nb import backend
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    return request.param


# -------------------------------------------------------------------------------- layers

def layer(eps, mu, d, theta, pol, k0=K0):
    """``(r, t)`` of a layer in empty space for the tangential E, between its two faces. ``mu`` is the
    diagonal of the permeability; the wave runs in the x-z plane, z across the layer."""
    kx, kz0 = k0 * np.sin(theta), k0 * np.cos(theta)
    if pol == "s":                                                 # Ey, Hx, Hz
        kz = np.sqrt(mu[0] * (k0 ** 2 * eps - kx ** 2 / mu[2]) + 0j)
    else:                                                          # Ex, Ez, Hy
        kz = np.sqrt(k0 ** 2 * eps * mu[1] - kx ** 2 + 0j)
    kz = kz if kz.imag >= 0 else -kz                               # the wave that decays along z
    z = mu[0] * kz0 / kz if pol == "s" else kz / (eps * kz0)
    r0, turn = (z - 1) / (z + 1), np.exp(1j * kz * d)
    return r0 * (1 - turn ** 2) / (1 - r0 ** 2 * turn ** 2), (1 - r0 ** 2) * turn / (1 - r0 ** 2 * turn ** 2)


def wave(theta, pol, dl, structures, size=3.0):
    """A plane wave at ``theta`` in a cell of four by one cells."""
    source = em.PlaneWave(center=(0, 0, -size / 2 + 0.4), size=(em.inf, em.inf, 0), direction="+",
                          pol_angle=0 if pol == "p" else np.pi / 2, angle_theta=theta,
                          source_time=em.GaussianPulse(freq0=F0, fwidth=0.1 * F0))
    sides = (em.Boundary.bloch_from_source(source=source, domain_size=4 * dl, axis=0) if theta
             else em.Boundary.periodic())
    points = [em.FieldMonitor(name=name, center=(0, 0, z), size=(0, 0, 0), freqs=[F0], fields=["Ex", "Ey"])
              for name, z in (("before", -0.75), ("behind", 0.9))]
    return em.Simulation(
        size=(4 * dl, 0, size), run_time=3e-13, shutoff=1e-7, grid_spec=em.GridSpec.uniform(dl=dl),
        boundary_spec=em.BoundarySpec(x=sides, y=em.Boundary.periodic(), z=em.Boundary.pml(num_layers=20)),
        # the permittivity of a metal is staircased unless asked for otherwise
        subpixel=em.SubpixelSpec(metal=em.VolumetricAveraging()),
        structures=structures, sources=[source], monitors=points)


def reflected(medium, d, theta, pol, dl, shift=0.0, size=3.0):
    """``(r, t)`` of a layer of thickness ``d`` around ``shift`` from two runs, with it and without."""
    box = em.Structure(geometry=em.Box(center=(0, 0, shift), size=(em.inf, em.inf, d)), medium=medium)
    runs = [openem.run(wave(theta, pol, dl, structures, size), verbose=False) for structures in ([box], [])]
    with_it, without = ({name: complex(np.ravel(getattr(run[name], "Ey" if pol == "s" else "Ex").values)[0])
                         for name in ("before", "behind")} for run in runs)
    kz = K0 * np.cos(theta)
    r = (with_it["before"] / without["before"] - 1) * np.exp(2j * kz * (-0.75 + d / 2 - shift))
    return r, with_it["behind"] / without["behind"] * np.exp(1j * kz * d)


def lost(tangent, mu=1.0):
    """The magnetic conductivity (ohm/um) of a magnetic loss tangent at ``F0``."""
    return tangent * 2 * np.pi * F0 * em.MU_0 * mu


@pytest.mark.parametrize("theta, pol", [(0.0, "s"), (np.pi / 4, "s"), (np.pi / 4, "p")])
@pytest.mark.parametrize("medium", [
    dict(permeability=2.0), dict(permittivity=4.0, permeability=2.0),
    dict(permittivity=2.0, permeability=2.5, magnetic_conductivity=lost(0.2, 2.5)),
    dict(permittivity=2.0, permeability=(1.5, 3.0, 2.0))], ids=["mu", "eps and mu", "loss", "three axes"])
def test_a_layer(medium, theta, pol, engine):
    """Amplitude and phase to second order in the cell where the faces lie on grid lines. A third of a cell
    from them the error falls more slowly, as it does for a dielectric layer: the volume of the mean is not
    a cell."""
    made, d = em.Medium(**medium), 0.4
    want = np.array(layer(made.permittivity, made.mu_diagonal(F0), d, theta, pol))
    cells = CELLS[engine]
    for shift, rate in ((0.0, 0.3), (cells[0] / 3, 0.6)):
        off = [np.abs(np.array(reflected(made, d, theta, pol, dl, shift)) - want).max() for dl in cells]
        print(f"PERMEABILITY|{engine}|layer {medium} {np.degrees(theta):.0f} {pol} {shift:.3f}|"
              f"{off[0]:.4f} {off[1]:.4f}")
        assert off[1] < 2 * cells[1] and off[1] < rate * off[0]


#: eps = mu = -1 at F0, with a little loss
FREE = dict(coeffs=[(np.sqrt(2) * F0, 0.02 * F0)])
RESONANCE = em.Lorentz(eps_inf=1.5, coeffs=[(1.2, 1.2 * F0, 0.05 * F0)])


@pytest.mark.parametrize("theta, pol", [(0.0, "s"), (np.pi / 4, "s"), (np.pi / 4, "p")])
@pytest.mark.parametrize("medium, shift", [
    (em.Drude(**FREE, permeability=em.Drude(**FREE)), 0.0),
    (em.Medium(permittivity=2, permeability=RESONANCE), 0.0),
    (em.Medium(permittivity=2, permeability=RESONANCE, magnetic_conductivity=lost(0.1)), 1 / 3),
    (em.Medium(permittivity=2, permeability=(RESONANCE, 2.0, em.Drude(**FREE))), 0.0)],
    ids=["minus one", "resonance", "resonance and loss", "three axes"])
def test_a_layer_whose_permeability_depends_on_the_frequency(medium, shift, theta, pol, engine):
    want = np.array(layer(medium.eps_model(F0), medium.mu_diagonal(F0), 0.4, theta, pol))
    cells = CELLS[engine]
    off = [np.abs(np.array(reflected(medium, 0.4, theta, pol, dl, shift * cells[0])) - want).max()
           for dl in cells]
    print(f"PERMEABILITY|{engine}|dispersive layer {medium.mu_diagonal(F0)} {np.degrees(theta):.0f} {pol}|"
          f"{off[0]:.4f} {off[1]:.4f} of {want}")
    assert off[1] < 3 * cells[1] and off[1] < (0.7 if shift else 0.35) * off[0]


@pytest.mark.parametrize("pol", ["s", "p"])
def test_a_half_space_at_45_degrees(pol, engine):
    """It runs into the absorbing layer, which takes the wave in it without sending any back."""
    made = em.Medium(permittivity=1.5, permeability=3.0)
    got, _ = reflected(made, 10.0, np.pi / 4, pol, 0.01, shift=5.0)
    kz0, kz = K0 / np.sqrt(2), K0 * np.sqrt(4.5 - 0.5)
    z = 3.0 * kz0 / kz if pol == "s" else kz / (1.5 * kz0)
    want = (z - 1) / (z + 1)
    print(f"PERMEABILITY|{engine}|half space {pol}|{got:.5f} {want:.5f}")
    assert abs(got - want) < 0.003


def test_one_number_for_every_axis_is_three_equal_ones(engine):
    one, three = (reflected(em.Medium(permeability=mu), 0.4, np.pi / 4, "s", 0.04)
                  for mu in (2.0, (2.0, 2.0, 2.0)))
    assert one == three


# ------------------------------------------------------------------------------- spheres

def mie(x: float, eps: float, mu: float) -> tuple[float, float]:
    """``(scattering, backscattering)`` cross-sections of a sphere times ``k^2``, from the exact series
    (Bohren and Huffman, Absorption and Scattering of Light by Small Particles, 1983, equation 4.53)."""
    from scipy.special import spherical_jn, spherical_yn

    n = np.arange(1, int(x + 4 * x ** (1 / 3) + 10))

    def psi(z):
        j = spherical_jn(n, z)
        return z * j, j + z * spherical_jn(n, z, True)

    (p, dp), y = psi(x), spherical_yn(n, x)
    xi, dxi = p + 1j * x * y, dp + 1j * (y + x * spherical_yn(n, x, True))
    (q, dq), m = psi(np.sqrt(eps * mu) * x), np.sqrt(eps / mu)
    a = (m * q * dp - p * dq) / (m * q * dxi - xi * dq)
    b = (q * dp - m * p * dq) / (q * dxi - m * xi * dq)
    w = 2 * n + 1
    return (2 * np.pi * np.sum(w * (abs(a) ** 2 + abs(b) ** 2)),
            np.pi * abs(np.sum(w * (-1.0) ** n * (a - b))) ** 2)


@pytest.mark.parametrize("eps, mu", [(1.0, 2.0), (4.0, 2.0)])
def test_a_sphere(eps, mu, engine):
    from openem import farfield, spec
    built = spec.build({
        "unit": "mm", "frequency": {"min": 9.9, "max": 10.1, "points": 3, "unit": "GHz"},
        "objects": [{"name": "ball", "shape": "sphere", "center": [1, 2, 3], "radius": 5,
                     "material": {"permittivity": eps, "permeability": mu}}],
        "sources": [{"type": "plane_wave", "axis": "x", "direction": "-", "polarization": "z",
                     "box": "auto"}],
        "monitors": [{"name": "far", "type": "far_field", "frequencies": [10.0]}],
        "mesh": {"cells_per_wavelength": 14}})
    data = openem.run(built.sim, verbose=False)
    record, = built.far_fields
    pattern, = farfield.from_data(data, record)
    got = farfield.cross_sections(pattern, record["wave"],
                                  float(data[record["wave"]["taken"]].flux.values.item()))
    k = 2 * np.pi * 1e10 / farfield.C0
    want = mie(k * 5e-3, eps, mu)
    got = got["scattering_m2"] * k ** 2, got["radar_back_m2"] * k ** 2, got["absorption_m2"] * k ** 2
    print(f"PERMEABILITY|{engine}|sphere {eps} {mu}|{got} want {want}")
    assert got[0] == pytest.approx(want[0], rel=0.04)
    assert got[1] == pytest.approx(want[1], abs=0.05 * want[0])
    assert abs(got[2]) < 0.02 * want[0]


# ------------------------------------------------------------- a cavity and a coaxial line

def test_the_modes_of_a_filled_cavity(engine):
    """A flat box of 1.0 um x 0.8 um between conducting walls, its left half empty and its right half filled:
    the lowest modes, against the roots of the equation at the surface. With ``E`` across the plane, and
    ``k1^2 = (w/c)^2 - q^2``, ``k2^2 = eps mu (w/c)^2 - q^2`` for ``q = n pi / b``,

        tan(k1 a / 2) / k1 + mu tan(k2 a / 2) / k2 = 0 ."""
    from scipy.optimize import brentq
    a, b, eps, mu = 1.0, 0.8, 1.5, 2.5
    probes = [em.FieldTimeMonitor(name=f"at{i}", center=(x, y, 0), size=(0, 0, 0), fields=["Ez"], start=3e-14)
              for i, (x, y) in enumerate(((0.31, 0.17), (-0.23, 0.11), (0.1, -0.3)))]
    pulse = em.GaussianPulse(freq0=2.6e14, fwidth=1e14)
    sim = em.Simulation(
        size=(a, b, 0), run_time=4e-13, shutoff=0, grid_spec=em.GridSpec.uniform(dl=0.02), monitors=probes,
        structures=[em.Structure(geometry=em.Box(center=(a, 0, 0), size=(2 * a, em.inf, em.inf)),
                                 medium=em.Medium(permittivity=eps, permeability=mu))],
        sources=[em.PointDipole(center=(-0.37, -0.27, 0), polarization="Ez", source_time=pulse)],
        boundary_spec=em.BoundarySpec(x=em.Boundary.pec(), y=em.Boundary.pec(), z=em.Boundary.periodic()))
    data = openem.run(sim, verbose=False)
    fields = [data[p.name].Ez for p in probes]
    got = resonance.find(fields[0].t.values, [e.values.ravel() for e in fields], (1e14, 4e14), weakest=1e-3)

    def at_the_surface(f, n):                      # the equation times both cosines, so without poles
        k = [np.sqrt(v * (2 * np.pi * f / em.C_0) ** 2 - (n * np.pi / b) ** 2 + 0j) for v in (1.0, eps * mu)]
        s, c = zip(*((np.sin(v * a / 2) / v, np.cos(v * a / 2)) for v in k))
        return (s[0] * c[1] + mu * s[1] * c[0]).real
    want, freqs = [], np.linspace(1e14, 4e14, 4001)
    for n in (1, 2, 3):
        values = [at_the_surface(f, n) for f in freqs]
        want += [brentq(at_the_surface, freqs[i], freqs[i + 1], args=(n,)) for i in range(freqs.size - 1)
                 if values[i] * values[i + 1] < 0]
    print(f"PERMEABILITY|{engine}|cavity|{np.array(got.freq) / np.array(sorted(want)) - 1}")
    assert len(want) > 4 and got.freq == pytest.approx(sorted(want), rel=4e-3)
    assert np.all(np.abs(got.q) > 1e4)


def _line(mu, eps, dl=0.1, **more):
    """A round coaxial line along z, 1 mm in 3 mm, with an outer conductor of any form outside."""
    around = [em.Structure(geometry=em.Box(size=(8e3, 8e3, em.inf)), medium=em.PECMedium()),
              em.Structure(geometry=em.Cylinder(radius=3e3, length=em.inf, axis=2),
                           medium=em.Medium(permittivity=eps, permeability=mu)),
              em.Structure(geometry=em.Cylinder(radius=1e3, length=em.inf, axis=2), medium=em.PECMedium())]
    return em.Simulation(
        size=(6.6e3, 6.6e3, 12e3), run_time=6e-10, grid_spec=em.GridSpec.uniform(dl=dl * 1e3),
        structures=around, attrs={"openem": {"conformal": True}},
        boundary_spec=em.BoundarySpec(x=em.Boundary.pec(), y=em.Boundary.pec(), z=em.Boundary.pml()), **more)


def test_the_impedance_of_a_filled_coaxial_line(engine):
    """``60 ohm sqrt(mu / eps) ln(b / a)`` from voltage and current of the mode, and the wave of that mode in
    a run: nothing comes back and the phase turns with ``sqrt(eps mu)``."""
    f, plane = 1e10, em.Box(size=(em.inf, em.inf, 0))
    mode = em.ModeSpec(num_modes=1)

    def impedance(mu, eps):
        found = em.ModeSolver(simulation=_line(mu, eps), plane=plane, mode_spec=mode, freqs=[f],
                              colocate=False).solve()
        ex, hx, hy = (getattr(found, c).isel(f=0, mode_index=0, z=0) for c in ("Ex", "Hx", "Hy"))
        along = ex.sel(y=0, method="nearest")
        volts = complex((along.where((along.x > 0), 0.0)).sum()) * 100.0
        side = 2e3
        at = [s * side for s in (-1, 1)]
        up = [complex(hy.sel(x=s, method="nearest").where(abs(hy.y) < side, 0.0).sum()) * 100.0 for s in at]
        over = [complex(hx.sel(y=s, method="nearest").where(abs(hx.x) < side, 0.0).sum()) * 100.0 for s in at]
        return volts / (up[1] - up[0] - over[1] + over[0]), float(found.n_eff.values.item())
    (z1, n1), (z, n) = impedance(1.0, 2.0), impedance(3.0, 2.0)
    print(f"PERMEABILITY|{engine}|coax|{z1:.3f} {z:.3f} {n1:.6f} {n:.6f}")
    assert abs(z) == pytest.approx(59.96 * np.sqrt(3 / 2) * np.log(3), rel=0.03)
    assert z / z1 == pytest.approx(np.sqrt(3), rel=1e-3)
    assert n / n1 == pytest.approx(np.sqrt(3), rel=1e-4) and n == pytest.approx(np.sqrt(6), rel=2e-3)

    planes = [em.ModeMonitor(name=name, center=(0, 0, at), size=(em.inf, em.inf, 0), freqs=[f],
                             mode_spec=mode) for name, at in (("near", -2e3), ("far", 3e3))]
    dl, near = (0.1, 5e-3) if engine == "gpu" else (0.2, 2e-2)
    data = openem.run(_line(3.0, 2.0, dl, monitors=planes, sources=[em.ModeSource(
        center=(0, 0, -4e3), size=(em.inf, em.inf, 0), direction="+", mode_spec=mode,
        source_time=em.GaussianPulse(freq0=f, fwidth=f / 4))]), verbose=False)
    amps = {name: data[name].amps.isel(f=0, mode_index=0) for name in ("near", "far")}
    forward = [complex(amps[name].sel(direction="+")) for name in ("near", "far")]
    turned = np.angle(forward[1] / forward[0]) / (2 * np.pi * f / em.C_0 * 5e3)
    whole = 2 * np.pi / (2 * np.pi * f / em.C_0 * 5e3)
    index = turned + whole * np.round((np.sqrt(6) - turned) / whole)
    back = [abs(complex(a.sel(direction="-"))) for a in amps.values()]
    print(f"PERMEABILITY|{engine}|coax run|{np.abs(forward)} back {back} index {index:.4f}")
    assert np.abs(forward) == pytest.approx(1.0, abs=3e-3) and max(back) < (0.01 if engine == "gpu" else 0.03)
    assert index == pytest.approx(np.sqrt(6), rel=near)


# ------------------------------------------------------------------- the table and refusals

def _block(**more):
    made = em.Structure(geometry=em.Box(center=(0, 0, 0.23), size=(em.inf, em.inf, 0.5)),
                        medium=em.Medium(permeability=(2.0, 3.0, 4.0)))
    return em.Simulation(**{**dict(
        size=(0.4, 0.4, 2.0), run_time=1e-14, structures=[made],
        grid_spec=em.GridSpec(grid_x=em.UniformGrid(dl=0.1), grid_y=em.UniformGrid(dl=0.1),
                              grid_z=em.CustomGrid(dl=(0.1,) * 8 + (0.2,) * 2 + (0.05,) * 4 + (0.1,) * 6)),
        boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(),
                                      z=em.Boundary.pec()),
        sources=[em.PointDipole(center=(0, 0, -0.5), polarization="Ex",
                                source_time=em.GaussianPulse(freq0=F0, fwidth=0.1 * F0))]), **more})


def test_the_mean_at_a_surface():
    """Arithmetic for the components along it, whose volume has a cell from line to line for its base, and
    harmonic for the one across, whose volume reaches from the middle of one cell to the middle of the next.
    The volumes are double pyramids (openem.mixing) with their tips along the component."""
    scene = from_simulation(_block())
    table, edges = scene.permeability, np.array(scene.grid.axes[2].edges) * 1e6
    low, high = -0.02, 0.48

    def along(z, a, b):                            # the share below z of a base from a to b
        u = np.clip((2 * z - a - b) / (b - a), -1, 1)
        return 0.5 + 0.75 * u - 0.25 * u ** 3

    def across(z, a, tip, b):                      # of one with its base at ``tip`` and its tips at a and b
        u = np.where(z < tip, np.clip((z - a) / (tip - a), 0, 1), np.clip((b - z) / (b - tip), 0, 1)) ** 3
        return np.where(z < tip, (tip - a) * u, b - a - (b - tip) * u) / (b - a)
    middles = 0.5 * (edges[1:] + edges[:-1])
    inside = along(high, edges[:-1], edges[1:]) - along(low, edges[:-1], edges[1:])
    want = {0: 1 + inside, 1: 1 + 2 * inside}
    inside = np.subtract(*(across(z, middles[:-1], edges[1:-1], middles[1:]) for z in (high, low)))
    want[2] = np.r_[1.0, 1 / (1 - 0.75 * inside)]
    for axis, mu in want.items():
        got = np.ones(scene.shape)
        got.reshape(-1)[table.cell[table.comp == axis]] = table.mu[table.comp == axis]
        assert np.allclose(got, mu, atol=1e-6), axis
    assert not table.sigma.any()


def _halved(side: str, **more):
    """A thin sheet and a ball of magnetic media on the plane x = 0 below a magnetic layer, all between four
    conducting walls and lit by two equal dipoles; or the half of it on one ``side`` of a magnetic wall in
    that plane."""
    at, size, x = {"whole": (0, 2, ("PEC", "PEC")), "low": (0.5, 1, ("PMC", "PEC")),
                   "high": (-0.5, 1, ("PEC", "PMC"))}[side]
    walls = {"PEC": em.PECBoundary(), "PMC": em.PMCBoundary()}
    bodies = ((em.Sphere(center=(0, 0, 0.05), radius=0.33),
               em.Medium(permittivity=2, permeability=(2, 3, 4))),
              (em.Box(center=(0, 0, -0.55), size=(0.06, em.inf, 0.3)), em.Medium(permeability=6.0)),
              (em.Box(center=(0, 0, 1.0), size=(em.inf, em.inf, 0.8)),
               em.Medium(permittivity=1.5, permeability=2.0, magnetic_conductivity=lost(0.1, 2.0))))
    pulse = em.GaussianPulse(freq0=0.5 * F0, fwidth=0.1 * F0)
    return em.Simulation(**{**dict(
        center=(at, 0, 0), size=(size, 0.8, 2.4), run_time=2e-13, grid_spec=em.GridSpec.uniform(dl=0.1),
        structures=[em.Structure(geometry=shape, medium=medium) for shape, medium in bodies],
        sources=[em.PointDipole(center=(q, 0.1, -0.6), polarization="Ey", source_time=pulse)
                 for q in (-0.4, 0.4) if abs(q - at) < 0.5 * size],
        monitors=[em.FluxMonitor(name="power", center=(at, 0, 0.9), size=(em.inf, em.inf, 0), freqs=[F0 / 2]),
                  em.FieldMonitor(name="line", center=(0, 0.1, 0.9), size=(em.inf, 0, 0), freqs=[F0 / 2])],
        boundary_spec=em.BoundarySpec(x=em.Boundary(minus=walls[x[0]], plus=walls[x[1]]), y=em.Boundary.pec(),
                                      z=em.Boundary(minus=em.PECBoundary(), plus=em.Absorber()))), **more})


def test_the_mean_at_a_magnetic_wall_is_that_of_the_whole_model():
    whole, half = (from_simulation(_halved(side)) for side in ("whole", "low"))
    full, part = np.ones((3, *whole.shape)), np.ones((3, *half.shape))
    for out, scene in ((full, whole), (part, half)):
        out[(scene.permeability.comp, *np.unravel_index(scene.permeability.cell, scene.shape))] = (
            scene.permeability.mu)
    assert part[0, 0].max() > 3                     # the sheet fills most of the volume of Hx on the wall
    assert np.allclose(part, full[:, half.shape[0]:], atol=1e-9)


def test_half_of_a_model_with_a_magnetic_wall(engine):
    """Gives what the whole gives, power through a plane in a magnetic medium that ends at the wall too."""
    runs = {side: openem.run(_halved(side), verbose=False) for side in ("whole", "low", "high")}
    power = {side: float(np.ravel(run["power"].flux.values)[0]) for side, run in runs.items()}
    print("PERM|wall", engine, power)
    assert 2 * power["low"] == pytest.approx(power["whole"], rel=1e-4)
    assert 2 * power["high"] == pytest.approx(power["whole"], rel=0.03)          # on another grid
    for name in ("Ey", "Hx", "Hz"):
        want, got = (getattr(runs[side]["line"], name) for side in ("whole", "low"))
        want = np.interp(got.x.values, want.x.values, want.values.ravel())
        assert np.abs(got.values.ravel() - want).max() < 1e-4 * np.abs(want).max(), name


def test_the_modes_of_half_a_cross_section_with_a_magnetic_wall():
    """A guide with a magnetic strip along its middle: the half on either side of a magnetic wall has the
    index of the whole, the wall on the first line or in the middle of the last cell."""
    from openem import waveguide
    v = np.linspace(0, 0.4e-6, 9)

    def index(u, **walls):
        lines, middles = np.abs(u[:-1]), np.abs(0.5 * (u[1:] + u[:-1]))
        mu = [1 + 2.0 * np.repeat((at < 0.17e-6)[:, None], v.size - 1, axis=1) * k
              for at, k in ((lines, 1.0), (middles, 0.5), (middles, 1.5))]
        return waveguide.solve(u, v, [np.full(m.shape, 2.0) for m in mu], F0, mu=mu, **walls).n_eff[0]
    even, odd = (np.linspace(-0.5e-6, 0.5e-6, n + 1) for n in (20, 21))
    assert index(even[10:], symmetry=(1, 0)) == pytest.approx(index(even), rel=1e-9)
    assert index(odd[:12], upper=(1, 0)) == pytest.approx(index(odd), rel=1e-9)


def _resonant(**more):
    """A ball whose permeability depends on the frequency, half in another one: every kind of mean."""
    ball = em.Structure(geometry=em.Sphere(radius=0.45), medium=em.Medium(
        permeability=RESONANCE, magnetic_conductivity=lost(0.1)))
    return _block(size=(1, 1, 2), structures=[*_block().structures, ball], **more)


def test_the_poles_of_a_mean_are_those_of_the_mean_at_every_frequency():
    from openem.cpml import MU_0
    from openem.scene import permeability
    sim = _resonant()
    scene = from_simulation(sim)
    table, dt = scene.permeability, scene.dt
    p = 2 / dt * table.am1 / (2 + table.am1)
    r = table.b * 2 / dt * (1 - p * dt / 2)
    owner = np.repeat(np.arange(table.n_entry), table.n_poles)
    assert (table.n_poles > 0).sum() > 100 and p.real.max() <= 0
    for f in (0.3 * F0, F0, 1.2 * F0, 3 * F0):
        s = -2j * np.pi * f
        got = table.mu + 0j
        np.add.at(got, owner, r / (s - p) + r.conj() / (s - p.conj()))
        got += table.sigma / MU_0 / s
        for axis in range(3):
            mine = (table.comp == axis) & (table.n_poles > 0)
            want = permeability.averaged(sim, axis, f).ravel()[table.cell[mine]]
            assert np.allclose(got[mine], want, rtol=1e-4), (axis, f)


def test_a_scene_keeps_its_table(tmp_path):
    from openem import serialize
    for sim in (_block(), _resonant()):
        scene = from_simulation(sim)
        serialize.save(scene, tmp_path / "scene.npz")
        again = serialize.load(tmp_path / "scene.npz").permeability
        for name in ("comp", "cell", "mu", "sigma", "pole_ofs", "am1", "b"):
            assert np.array_equal(getattr(again, name), getattr(scene.permeability, name)), name


def test_a_scene_without_a_magnetic_medium_has_none():
    plain = em.Structure(geometry=em.Box(size=(1, 1, 1)), medium=em.Medium(permittivity=2, permeability=1.0))
    assert from_simulation(_block(structures=[plain])).permeability is None


def test_what_is_refused():
    wave_in_it = em.PlaneWave(center=(0, 0, 0.3), size=(em.inf, em.inf, 0), direction="+",
                              source_time=em.GaussianPulse(freq0=F0, fwidth=0.1 * F0))
    with pytest.raises(NotImplementedError, match="PlaneWave .* magnetic medium"):
        from_simulation(_block(sources=[wave_in_it]))
    with pytest.raises(NotImplementedError, match="matched layer"):
        from_simulation(_resonant(boundary_spec=em.BoundarySpec.pml(x=True)))
    rod = em.Structure(geometry=em.Cylinder(radius=0.22, length=em.inf), medium=em.LossyMetalMedium(
        conductivity=10.0, frequency_range=(0.5 * F0, 1.5 * F0)))
    cut = em.SubpixelSpec(lossy_metal=em.SurfaceImpedance(timestep_reduction=0.3))
    with pytest.raises(NotImplementedError, match="loss of a conductor"):
        from_simulation(_block(structures=[*_block().structures, rod], subpixel=cut,
                               attrs={"openem": {"conformal": True}}))
    # a monitor whose modes cannot be worked out is refused before the run, and one outside the medium is not
    for z in (0.3, -0.7):
        sim = _block(monitors=[em.ModeMonitor(name="m", center=(0, 0, z), size=(em.inf, em.inf, 0),
                                              freqs=[F0], mode_spec=em.ModeSpec(angle_theta=0.1))])
        if z < 0:
            assert from_simulation(sim).permeability is not None
            continue
        with pytest.raises(NotImplementedError, match="at an angle to its plane"):
            from_simulation(sim)
    with pytest.raises(ValueError, match="permeability"):
        em.Medium(permeability=0.0)
    with pytest.raises(ValueError, match="magnetic_conductivity"):
        em.Medium(magnetic_conductivity=-1.0)
    with pytest.raises(ValueError, match="permeability"):
        em.PECMedium(permeability=2.0)
    from openem import gradient
    with pytest.raises(NotImplementedError, match="permeability"):
        gradient.sensitivity(_block(), lambda data: 0.0)


def test_the_surface_resistance_of_a_magnetic_metal():
    """It grows as the square root of the permeability."""
    from openem.scene import surface
    plain, iron = (em.LossyMetalMedium(conductivity=10.0, permeability=mu, frequency_range=(1e9, 2e9))
                   for mu in (1.0, 100.0))
    assert surface.surface_resistance(iron) == pytest.approx(10 * surface.surface_resistance(plain), rel=1e-4)


def test_a_description_with_a_magnetic_material():
    """The magnetic loss tangent holds at the middle of the band."""
    from openem import spec
    given = {"unit": "mm", "frequency": {"min": 9, "max": 11},
             "materials": {"core": {"permittivity": 5, "permeability": 3, "magnetic_loss_tangent": 0.02}},
             "objects": [{"shape": "box", "center": [0, 0, 4], "size": [4, 4, 1], "material": "core"}],
             "sources": [{"type": "dipole", "center": [0, 0, 2], "polarization": "x"}]}
    medium = spec.build(given).sim.structures[0].medium
    assert medium.mu_diagonal(1e10) == pytest.approx((3 + 0.06j,) * 3)
    for wrong in ({"permeability": 0}, {"magnetic_loss_tangent": -1},
                  {"conductivity": 1e6, "magnetic_loss_tangent": 1}):
        with pytest.raises(spec.SpecError):
            spec.build({**given, "materials": {"core": wrong}})
