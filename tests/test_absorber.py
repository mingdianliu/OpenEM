# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The adiabatic absorber (``Absorber`` boundary).

Its layers have an electric loss, which is part of the conductivity of the scene, and a magnetic
one, a factor on H in every step (``scene.boundaries._absorber_loss``). Checked here:

- the two profiles, against the formula written out for one cell of each kind;
- a wave in vacuum: a matched layer, so the wave dies as exp(-integral of the loss) and what comes
  back from the wall behind it has gone through the layer twice;
- the reflection of the silicon waveguide of Tidy3D's example AbsorbingBoundaryReflection, against
  the amplitudes archived from Tidy3D;
- a dispersive medium that fills the layers: the field dies and does not come back;
- the solver for the GPU gives the fields of the one for the CPU.
"""

from __future__ import annotations

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem import cpml
from openem import scene as scene_mod

F0 = 5.0e14
DL = 0.03


def _absorber(nl: int, sigma_max: float) -> "td.Boundary":
    par = td.AbsorberParams(sigma_order=3, sigma_min=0.0, sigma_max=sigma_max)
    return td.Boundary(plus=td.Absorber(num_layers=nl, parameters=par), minus=td.Absorber(num_layers=nl))


def _column(nl: int, sigma_max: float = 6.4, medium=None, direction: str = "+") -> "td.Simulation":
    """A plane wave along z in a uniform medium between an upper absorber with the given
    ``sigma_max`` and a lower one that always has the usual strength; the monitor lies below the
    source."""
    return td.Simulation(
        size=(4 * DL, 4 * DL, 2.0), grid_spec=td.GridSpec.uniform(dl=DL),
        medium=medium or td.Medium(),
        sources=[td.PlaneWave(center=(0, 0, 0.2), size=(td.inf, td.inf, 0), direction=direction,
                              source_time=td.GaussianPulse(freq0=F0, fwidth=0.1 * F0))],
        monitors=[td.FluxMonitor(center=(0, 0, -0.3), size=(td.inf, td.inf, 0), freqs=[F0],
                                 name="back")],
        run_time=2.5e-13, shutoff=0,
        boundary_spec=td.BoundarySpec(x=td.Boundary.periodic(), y=td.Boundary.periodic(),
                                      z=_absorber(nl, sigma_max)))


def test_the_two_loss_profiles():
    """One cell of each kind at both ends, by the formula 2 sigma_max s^3 / N, and nothing between
    the layers. The loss does not depend on the medium."""
    n, sigma_max = 40, 5.0
    sims = [_column(n, sigma_max, m) for m in (None, td.Medium(permittivity=4.0))]
    for sim in sims:
        sc = scene_mod.from_simulation(sim)
        assert not sc.pml and [(s.axis, s.g0, s.magnetic) for s in sc.absorbers] == [
            (2, 0, True), (2, sc.shape[2] - n, True)]
        nz = sc.shape[2]

        def loss(s, strength=sigma_max):
            return 2 * strength * s ** 3 / n

        unit = cpml.EPSILON_0 / sc.dt
        for arr in (sc.sigma_ex, sc.sigma_ey, sc.sigma_ez):
            assert np.all(arr[:, :, n:nz - n] == 0.0)
            assert np.all(np.diff(arr[0, 0, :n]) < 0) and np.all(np.diff(arr[0, 0, nz - n:]) > 0)
        # seventh cell of the upper layers and its mirror image: Ex on the line, Ez in the middle
        np.testing.assert_allclose(sc.sigma_ex[1, 1, nz - n + 6], loss(6.5 / n) * unit)
        np.testing.assert_allclose(sc.sigma_ex[1, 1, n - 6], loss(6.5 / n, 6.4) * unit)
        np.testing.assert_allclose(sc.sigma_ez[1, 1, nz - n + 6], loss(6.5 / n) * unit)
        np.testing.assert_allclose(sc.sigma_ez[1, 1, n - 1 - 6], loss(6.5 / n, 6.4) * unit)
        low, high = sc.absorbers
        np.testing.assert_allclose(high.decay_half[6], np.exp(-loss(6 / n)))       # Hx, Hy
        np.testing.assert_allclose(low.decay_half[n - 1 - 6], np.exp(-loss(6 / n, 6.4)))
        np.testing.assert_allclose(high.decay_int[6], np.exp(-loss(6 / n)))        # Hz
        np.testing.assert_allclose(low.decay_int[n - 6], np.exp(-loss(6 / n, 6.4)))
    with pytest.raises(NotImplementedError, match="sigma_min"):
        par = td.AbsorberParams(sigma_min=0.1, sigma_max=6.4)
        edge = td.Boundary(plus=td.Absorber(parameters=par), minus=td.Absorber(parameters=par))
        scene_mod.from_simulation(sims[0].updated_copy(
            boundary_spec=sims[0].boundary_spec.updated_copy(z=edge)))


def _reflection(sc, nl: int) -> float:
    """The power that the upper layers of ``_column`` send back at ``F0``, from the two update
    equations written for one frequency and followed from the wall, where the tangential E is 0,
    down to the free cells, where the two waves of the grid are told apart."""
    z = np.exp(-2j * np.pi * F0 * sc.dt)
    dl = float(sc.grid.axes[2].dl[-1])
    half = np.asarray(sc.sigma_ex)[0, 0, -nl:] * sc.dt / (2 * cpml.EPSILON_0)
    fade = sc.absorbers[-1].decay_half
    # H in units of E: H' = fade (H - r dE), E' (1 + half) = E (1 - half) - r dH, r = c dt / dl
    r = cpml.C_0 * sc.dt / dl
    e, h = 0.0, 1.0                                     # on the wall and in the last cell
    for a, f in zip(half[::-1], fade[::-1]):
        upper = h
        # the line below this H: H (z^1/2 - f z^-1/2) = -f r (E_above - E_below)
        below = e + h * (z ** 0.5 - f * z ** -0.5) / (f * r)
        e = below
        # and the H below that line: E ((1 + a) z^1/2 - (1 - a) z^-1/2) = -r (H_above - H_below)
        h = upper + e * ((1 + a) * z ** 0.5 - (1 - a) * z ** -0.5) / r
    lines = [e]
    for _ in range(2):                                  # two more lines without loss
        e = e + h * (z ** 0.5 - z ** -0.5) / r
        h = h + e * (z ** 0.5 - z ** -0.5) / r
        lines.append(e)
    step = np.exp(2j * np.arcsin(np.sin(np.pi * F0 * sc.dt) / r))       # phase of a cell, upwards
    up, down = np.linalg.solve([[1, 1], [step ** -1, step]], lines[:2])
    assert abs(up * step ** -2 + down * step ** 2 - lines[2]) < 1e-9 * abs(up)
    return abs(down / up) ** 2


@pytest.mark.parametrize("nl, sigma_max", [(20, 1.0), (40, 0.7)])
def test_a_wave_in_vacuum_dies_as_in_a_matched_layer(nl, sigma_max):
    """With little loss the wave gets to the wall and back. What the solver finds is what the update
    equations give for one frequency, and that is close to a layer that reflects nothing on the
    way: exp(-4 integral) of the power, with the loss 2 sigma_max s^3 / N per step taken over the
    dl / (c dt) steps that the wave spends in each of the N layers."""
    from openem import cpu_solver
    from openem import flux as flux_mod

    def power(direction):
        sc = scene_mod.from_simulation(_column(nl, sigma_max, direction=direction))
        res = cpu_solver.run(sc, use_shutoff=False, verbose=False)
        return abs(float(flux_mod.plane_flux(res.phasors["back"].data, sc.grid)[0])), sc

    returned, sc = power("+")
    sent, _ = power("-")
    want = _reflection(sc, nl)
    assert returned / sent == pytest.approx(want, rel=0.01)
    steps = float(sc.grid.axes[2].dl[-1]) / (cpml.C_0 * sc.dt)
    matched = np.exp(-4 * np.sum(2 * sigma_max * ((np.arange(nl) + 0.5) / nl) ** 3 / nl) * steps)
    assert 0.01 < matched < 0.6 and want == pytest.approx(matched, rel=0.15)


def test_a_dispersive_medium_in_the_layers_stays_stable():
    """A metal-like and a resonant medium that begin above the source and run through the layers: with
    the source long over, what is left after 2,100 and 4,200 steps is rounding noise, and stays so."""
    from openem import cpu_solver

    drude = td.Drude(eps_inf=1.0, coeffs=[(3.0e14, 2.0e13)])                 # a dielectric above 3e14 Hz
    lorentz = td.Lorentz(eps_inf=2.0, coeffs=[(1.0, 7.0e14, 1.0e13)])
    for medium in (drude, lorentz):
        block = td.Structure(geometry=td.Box.from_bounds((-9, -9, 0.4), (9, 9, 9)), medium=medium)
        sc = scene_mod.from_simulation(_column(20).updated_copy(structures=[block]))
        assert sc.absorbers and all(s.magnetic for s in sc.absorbers)
        left = []
        for steps in (600, 2100, 4200):
            res = cpu_solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False, return_fields=True)
            left.append(max(float(np.abs(res.fields[c]).max()) for c in ("Ex", "Ey", "Ez")))
        assert np.isfinite(left).all() and max(left[1:]) < 1e-4 * left[0], (medium.type, left)


def test_a_fully_anisotropic_medium_in_the_layers():
    """A block of glass that runs through the layers, written as a full tensor, takes the loss of the
    layers as the plain glass does; so does a crystal whose axes are turned."""
    from openem import cpu_solver

    turn = np.deg2rad(30)
    r = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    crystal = (r @ np.diag([5.0, 2.5, 4.0]) @ r.T).round(12).tolist()
    left = []
    for medium in (td.Medium(permittivity=4.0),
                   td.FullyAnisotropicMedium(permittivity=np.diag([4.0] * 3).tolist()),
                   td.FullyAnisotropicMedium(permittivity=crystal)):
        block = td.Structure(geometry=td.Box.from_bounds((-9, -9, 0.4), (9, 9, 9)), medium=medium)
        sc = scene_mod.from_simulation(_column(20).updated_copy(structures=[block], subpixel=False))
        runs = [cpu_solver.run(sc, num_steps=n, use_shutoff=False, verbose=False, return_fields=True)
                for n in (600, 4200)]
        left.append([np.stack([np.asarray(run.fields[c]) for c in ("Ex", "Ey", "Ez")]) for run in runs])
    (glass, late), (as_tensor, late_tensor), (turned, late_turned) = left
    assert np.abs(as_tensor - glass).max() < 1e-4 * np.abs(glass).max()
    for early, end in ((as_tensor, late_tensor), (turned, late_turned)):
        assert np.abs(end).max() < 1e-2 * np.abs(early).max()


@pytest.mark.parametrize("in_the_layers", ["vacuum", "poles", "tensor"])
def test_the_solver_for_the_gpu_does_the_same(in_the_layers):
    """The column with a strong absorber above and the usual one below, on both solvers."""
    pytest.importorskip("cupy")
    from openem import cpu_solver, solver
    from openem.device import Kernels

    sim = _column(20, sigma_max=3.0)
    if in_the_layers != "vacuum":
        medium = (td.Lorentz(eps_inf=2.0, coeffs=[(1.0, 7.0e14, 1.0e13)]) if in_the_layers == "poles"
                  else td.FullyAnisotropicMedium(permittivity=[[4, 1, 0], [1, 3, 0], [0, 0, 2]]))
        sim = sim.updated_copy(structures=[td.Structure(
            geometry=td.Box.from_bounds((-9, -9, 0.4), (9, 9, 9)), medium=medium)])
    sc = scene_mod.from_simulation(sim)
    kw = dict(num_steps=400, use_shutoff=False, verbose=False, return_fields=True)
    cpu, gpu = cpu_solver.run(sc, **kw), solver.run(sc, kernels=Kernels(), **kw)
    for family in (("Ex", "Ey", "Ez"), ("Hx", "Hy", "Hz")):
        a, b = (np.stack([np.asarray(run.fields[c]) for c in family]) for run in (cpu, gpu))
        assert 0 < np.abs(a).max() and np.abs(a - b).max() <= 1e-5 * np.abs(a).max()


# Archived from Tidy3D for the simulation below: layers -> for the first, middle and last wavelength,
# the amplitudes of the mode that runs towards the absorber and of the one that comes back.
ARCHIVED = {
    20: [(0.592489320 + 0.758526218j, -0.021180899 + 0.166857678j),
         (0.670620798 - 0.715107392j, 0.088264740 - 0.152473140j),
         (-0.766557915 - 0.686178396j, -0.169455641 + 0.083136939j)],
    40: [(0.605259377 + 0.793437300j, -0.007190241 - 0.048400599j),
         (0.708651699 - 0.702067247j, -0.006744738 + 0.056440235j),
         (-0.724774433 - 0.687119942j, 0.034110013 - 0.055035356j)],
}


@pytest.mark.parametrize("layers", sorted(ARCHIVED))
def test_the_reflection_of_a_waveguide_is_that_of_tidy3d(layers):
    """The silicon waveguide of Tidy3D's example AbsorbingBoundaryReflection, which runs into the
    absorber. What the layers send back is met in amplitude and phase; the reflections are 0.17 and
    0.05 of the amplitude that arrives. The law of the layers follows from their published description
    and was not fitted to these numbers: the largest differences measured are 0.0063 (20 layers) and
    0.0071 (40 layers), and the limit is set from them."""
    pytest.importorskip("cupy")
    from openem.nb import backend

    wavelength = 1.55
    freqs = td.C_0 / np.array([1.5, 1.55, 1.6])
    length = 3 * wavelength
    plane, mode = (0, 1.5, 1.1), td.ModeSpec(num_modes=1, target_neff=3.47)
    sim = td.Simulation(
        size=(length, 0.5 + 2 * wavelength, 0.22 + 2 * wavelength), medium=td.Medium(permittivity=1.44 ** 2),
        grid_spec=td.GridSpec.auto(min_steps_per_wvl=25, wavelength=wavelength),
        structures=[td.Structure(geometry=td.Box(size=(td.inf, 0.5, 0.22)),
                                 medium=td.Medium(permittivity=3.47 ** 2))],
        sources=[td.ModeSource(
            center=(-length / 2 + wavelength / 2, 0, 0), size=plane, direction="+", mode_spec=mode,
            source_time=td.GaussianPulse(freq0=td.C_0 / wavelength,
                                         fwidth=0.5 * (freqs[0] - freqs[-1])))],
        monitors=[td.ModeMonitor(center=(length / 2 - wavelength / 2, 0, 0), size=plane,
                                 freqs=freqs, mode_spec=mode, name="mode")],
        run_time=1e-12, symmetry=(0, -1, 1),
        boundary_spec=td.BoundarySpec(x=td.Boundary.absorber(layers), y=td.Boundary.pml(),
                                      z=td.Boundary.pml()))
    amps = backend.openem_run(sim, verbose=False)["mode"].amps.isel(mode_index=0)
    there, back = (np.array([np.asarray(amps.sel(direction=d, f=f)).item() for f in freqs]) for d in "+-")
    want_there, want_back = np.array(ARCHIVED[layers]).T
    np.testing.assert_allclose(there / there[0], want_there / want_there[0], atol=0.02)
    assert np.max(np.abs(back / there - want_back / want_there)) < 0.008
