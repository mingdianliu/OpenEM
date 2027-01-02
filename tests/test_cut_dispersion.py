# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Conductors whose surfaces cut the cells (:mod:`openem.scene.conformal`) in media with a dispersion.

A cavity filled with a medium rings where ``f sqrt(eps(f))`` is the frequency of the empty one, and its field
is the same as with any other medium that has this permittivity there. So each test runs one scene twice: with
the poles, and with a plain medium of the same permittivity. They run with half of the usual time step: with
a whole one, which cut faces are raised for its sake depends on the permittivity at high frequencies, in
which the two media differ.
"""

import numpy as np
import pytest

from openem import cpu_solver, em
from openem.ports import ATTRS_KEY, CONFORMAL
from openem.scene import build

A = 1000.0                                                      # radius, um
#: ka of the lowest mode of an empty spherical cavity, and its frequency with a permittivity of 2.25
KA = 2.743707
F0 = KA * em.C_0 / (2 * np.pi * A) / 1.5
STEP = A / 6
HOLE = em.Sphere(radius=A, center=(0.13 * STEP, -0.21 * STEP, 0.37 * STEP))
#: lines on either side of the band: the permittivity is 2.0 in its middle and runs from 1.95 to 2.1
LINES = em.Lorentz(eps_inf=1.4, coeffs=[(0.5, 2.2 * F0, 0.0), (0.4, 0.2 * F0, 0.0)])


def _cavity(medium, structures, run=130.0):
    """A box with what is in it, off the grid nodes, a dipole and a probe."""
    return em.Simulation(
        size=(2 * A + 6 * STEP,) * 3, run_time=run / F0, shutoff=0.0, courant=0.5, medium=medium,
        structures=structures,
        sources=[em.PointDipole(center=(310, 170, 230), polarization="Ez",
                                source_time=em.GaussianPulse(freq0=F0, fwidth=0.3 * F0))],
        monitors=[em.FieldTimeMonitor(center=(-270, 330, -190), size=(0, 0, 0), fields=["Ez"], name="probe",
                                      interval=1)],
        boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary()), grid_spec=em.GridSpec.uniform(dl=STEP),
        subpixel=em.SubpixelSpec(pec=em.PECConformal(),
                                 lossy_metal=em.SurfaceImpedance(timestep_reduction=0.3)),
        attrs={ATTRS_KEY: {CONFORMAL: True}})


def _filled(medium, metal=em.PECMedium()):
    """A hollow sphere in a block of metal. The medium goes on behind the metal, where nobody sees it: so
    every cell has one medium."""
    return _cavity(medium, [em.Structure(medium=metal, geometry=em.ClipOperation(
        operation="difference", geometry_a=em.Box(size=(4 * A,) * 3), geometry_b=HOLE))])


def _with_ball(medium, metal=em.PECMedium(), run=130.0):
    """The hollow sphere in a vacuum, with a ball of the medium that runs into its wall."""
    ball = em.Sphere(radius=0.8 * A, center=(20, -35, 400))
    return _cavity(em.Medium(), run=run, structures=[
        em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=metal),
        em.Structure(geometry=HOLE, medium=em.Medium()),
        em.Structure(geometry=em.ClipOperation(operation="intersection", geometry_a=HOLE, geometry_b=ball),
                     medium=medium)])


def _rings(sim) -> tuple:
    """The frequency of the strongest line near that of the pulse, the signal and the scene."""
    scene = build.from_simulation(sim)
    v = np.asarray(cpu_solver.run(scene, use_shutoff=False, verbose=False).time_samples["probe"])
    v = np.moveaxis(v, 1, 0).reshape(v.shape[1], -1).sum(axis=1)
    f = np.fft.rfftfreq(16 * v.size, scene.dt)
    lines = np.abs(np.fft.rfft((v - v.mean()) * np.hanning(v.size), 16 * v.size))
    f0 = sim.sources[0].source_time.freq0
    near = np.flatnonzero((f > 0.8 * f0) & (f < 1.2 * f0))
    i = near[np.argmax(lines[near])]
    lo, mid, hi = np.log(lines[i - 1:i + 2])
    return float(f[i] + 0.5 * (lo - hi) / (lo - 2 * mid + hi) * f[1]), v, scene


def _plain(medium, f: float, dt: float):
    """The plain medium with the permittivity that ``medium`` has at ``f``, in steps of ``dt``."""
    eps = complex(medium.eps_model(np.tan(np.pi * f * dt) / (np.pi * dt)))
    return em.Medium(permittivity=eps.real, conductivity=2 * np.pi * f * em.EPSILON_0 * eps.imag)


def _share(scene, table) -> float:
    """The part of the cut edges that are in cells of ``table``."""
    size = int(np.prod(scene.grid.shape))
    cut, held = (t.astype(np.int64) * size + cell for t, cell in (
        (scene.conformal.edge_comp, scene.conformal.edge_cell), (table.comp, table.cell)))
    return float(np.isin(cut, held).mean())


def _stays(v) -> bool:
    """Whether the field of a closed cavity keeps its size: nothing may be added to it."""
    half = v.size // 2
    return bool(np.abs(v[half:]).max() < 1.5 * np.abs(v[:half]).max())


def test_a_cavity_full_of_a_medium_with_a_memory():
    got, v, scene = _rings(_filled(LINES))
    assert _share(scene, scene.dispersion) == 1.0
    same, _, _ = _rings(_filled(_plain(LINES, got, scene.dt)))
    assert got == pytest.approx(same, rel=2e-5)                 # 3e-3 off if the poles take the stored field
    exact = KA * em.C_0 / (2 * np.pi * A) / np.sqrt(float(np.real(LINES.eps_model(got))))
    assert got == pytest.approx(exact, rel=8e-3)
    assert _stays(v)


def test_a_body_that_ends_at_the_wall():
    """Its surface is slanted: there, a cell averages the medium with what is beside it."""
    got, v, scene = _rings(_with_ball(LINES))
    assert _share(scene, scene.dispersion_mix) > 0.1
    same, _, _ = _rings(_with_ball(_plain(LINES, got, scene.dt)))
    assert got == pytest.approx(same, rel=5e-5)
    assert _stays(v)


@pytest.mark.parametrize("scene_of", [_filled, _with_ball])
def test_a_loss_in_the_medium_and_in_the_wall(scene_of):
    """How fast the field fades. Beside a wall with a loss, edges are made slower as well. A loss fades by
    ``w eps'' / (2 eps' + w d eps'/dw)``: for the same rate as in a plain medium the line lies far above the
    band, so that the last term is small."""
    lossy = em.Lorentz(eps_inf=1.5, coeffs=[(0.8, 12 * F0, F0)])
    wall = em.LossyMetalMedium(conductivity=1.0, frequency_range=(0.8 * F0, 1.2 * F0))
    got, v, scene = _rings(scene_of(lossy, wall))
    same, w, other = _rings(scene_of(_plain(lossy, got, scene.dt), wall))
    assert got == pytest.approx(same, rel=1e-4)

    def rate(x, dt):
        quarter = x.size // 4
        first, last = (np.sqrt(np.mean(x[k * quarter:(k + 1) * quarter] ** 2)) for k in (1, 3))
        return np.log(first / last) / (2 * quarter * dt)

    assert rate(v, scene.dt) == pytest.approx(rate(w, other.dt), rel=0.02)


@pytest.mark.parametrize("sim", [_filled(LINES), _with_ball(LINES)], ids=["full", "ball"])
def test_the_same_by_both_solvers(sim):
    pytest.importorskip("cupy")
    from openem import solver
    from openem.device import Kernels

    scene = build.from_simulation(sim)
    settings = dict(num_steps=400, use_shutoff=False, verbose=False, return_fields=True)
    one = solver.run(scene, kernels=Kernels(), **settings).fields
    two = cpu_solver.run(scene, **settings).fields
    for key in ("Ex", "Ey", "Ez"):
        a, b = np.asarray(one[key]), np.asarray(two[key])
        assert np.abs(a - b).max() < 2e-4 * np.abs(b).max()
