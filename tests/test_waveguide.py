# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The mode solver (``openem.waveguide``): waveguides with a closed-form solution, Maxwell's
difference equations on the Yee grid, and the relations between modes. Only the last test needs
tidy3d."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import jn_zeros, jnp_zeros, jv, jvp, kv, kvp, yv, yvp

from openem.waveguide import Modes, overlap, solve

C0 = 299_792_458.0
EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-6
WAVELENGTH = 1.55e-6
FREQ = C0 / WAVELENGTH
K0 = 2 * np.pi / WAVELENGTH
SI2, OX2 = 3.48 ** 2, 1.444 ** 2
SLANT = np.arccos(0.8)


# ------------------------------------------------------------------------------ cross-sections


def positions(lines):
    """The cell centres and the lower lines of an axis."""
    return 0.5 * (lines[1:] + lines[:-1]), lines[:-1]


def sampled(u, v, eps_at):
    """``eps_at(u, v)`` at the places of Eu, Ev and Ew."""
    (uc, ul), (vc, vl) = positions(u), positions(v)
    return [eps_at(*np.meshgrid(a, b, indexing="ij")) for a, b in ((uc, vl), (ul, vc), (ul, vl))]


def slab(u, thickness, inside=SI2, outside=OX2):
    """A layer |u| < thickness / 2 on a plane with one cell in v; a line on a surface of the layer
    takes the mean."""
    def eps_at(x, _):
        edge = np.abs(np.abs(x) - thickness / 2) < 1e-6 * thickness
        return np.where(edge, (inside + outside) / 2,
                        np.where(np.abs(x) < thickness / 2, inside, outside))
    return sampled(u, np.array([0.0, 1e-6]), eps_at)


def strip(nu=36, nv=28, core=SI2, clad=OX2, seed=3):
    """A silicon strip of 0.5 x 0.22 um on an uneven grid of 1.8 x 1.4 um: ``(u, v, eps)``."""
    rng = np.random.default_rng(seed)
    lines = []
    for n, size in ((nu, 1.8e-6), (nv, 1.4e-6)):
        d = 1.0 + 0.4 * rng.random(n)
        x = np.concatenate([[0.0], np.cumsum(d)])
        lines.append((x / x[-1] - 0.5) * size)
    return *lines, sampled(*lines, lambda x, y: np.where((abs(x) < 0.25e-6) & (abs(y) < 0.11e-6),
                                                         core, clad))


def order(errors):
    """Order of convergence from the errors on two grids, the second twice as fine."""
    return np.log2(np.abs(errors[0]) / np.abs(errors[1]))


# -------------------------------------------------------------------------------- closed forms


def slab_index(thickness, polarization, m, inside=SI2, outside=OX2):
    """Mode ``m`` of the symmetric slab: ``x tan(x - m pi/2) = r sqrt(V^2 - x^2)``."""
    r = 1.0 if polarization == "TE" else inside / outside
    big_v = 0.5 * K0 * thickness * np.sqrt(inside - outside)
    x = brentq(lambda x: x * np.tan(x - m * np.pi / 2) - r * np.sqrt(max(big_v ** 2 - x * x, 0.0)),
               m * np.pi / 2 + 1e-9, min((m + 1) * np.pi / 2 - 1e-9, big_v), xtol=1e-14)
    return np.sqrt(inside - (2 * x / (K0 * thickness)) ** 2)


def test_slab():
    exact = [slab_index(0.4e-6, *mode) for mode in (("TE", 0), ("TM", 0), ("TE", 1), ("TM", 1))]
    errors = []
    for cells in (20, 40):
        h = 0.4e-6 / cells
        u = np.arange(-8 * cells, 8 * cells + 1) * h
        modes = solve(u, [0.0, 1e-6], slab(u, 0.4e-6), FREQ, num_modes=4)
        errors.append(modes.n_eff.real - exact)
        np.testing.assert_allclose(modes.te_fraction(), [0, 1, 0, 1], atol=1e-12)
        assert np.all(modes.n_eff.imag == 0.0)
    assert np.all(np.abs(errors[1]) < 2e-3)
    assert np.all(order(errors) > 1.85)


def test_slab_on_a_plane_at_an_angle():
    """The same slab, 0.8 times as thick as what the plane cuts out of it. The TM modes have an E
    across the slanted surfaces, which leaves them first order."""
    exact = [slab_index(0.4e-6, *mode) for mode in (("TE", 0), ("TM", 0), ("TE", 1), ("TM", 1))]
    errors = []
    for cells in (40, 80):
        u = np.arange(-8 * cells, 8 * cells + 1) * 0.5e-6 / cells
        modes = solve(u, [0.0, 1e-6], slab(u, 0.5e-6), FREQ, num_modes=4, angle_theta=SLANT)
        errors.append(modes.n_eff.real - exact)
        assert np.all(np.abs(modes.n_eff.imag) < 1e-12)
    assert np.all(np.abs(errors[1]) < 2.5e-3)
    assert np.all(order(errors)[[0, 2]] > 1.9)          # TE0, TE1


def hollow(cells, phi=None, conductor=0):
    """Errors of TE10, TE20 and TE01 of an empty metal guide of 22.86 x 10.16 mm at 15 GHz, on a
    plane at an angle leaning to ``phi`` if given, with ``conductor`` cells of metal around it."""
    freq = 15e9
    k = 2 * np.pi * freq / C0
    a, b = 22.86e-3, 10.16e-3
    exact = [np.sqrt(1 - (np.pi * p / (a * k)) ** 2 - (np.pi * q / (b * k)) ** 2)
             for p, q in ((1, 0), (2, 0), (0, 1))]
    tilt = {}
    if phi is not None:
        a, b = (a / 0.8, b) if phi == 0.0 else (a, b / 0.8)
        tilt = {"angle_theta": SLANT, "angle_phi": phi}
    u = np.arange(-conductor, 2 * cells + conductor + 1) * a / (2 * cells)
    v = np.arange(-conductor, cells + conductor + 1) * b / cells
    tiny = 1e-6 * b
    pec = [part == 0 for part in sampled(u, v, lambda x, y: (
        (x > tiny) & (x < a - tiny) & (y > tiny) & (y < b - tiny)).astype(int))]
    eps = [np.ones((u.size - 1, v.size - 1))] * 3
    modes = solve(u, v, eps, freq, num_modes=3, pec=pec if conductor else None, **tilt)
    return modes.n_eff.real - exact, modes


@pytest.mark.parametrize("phi", [None, 0.0, np.pi / 2])
def test_hollow_metal_guide(phi):
    errors = [hollow(cells, phi)[0] for cells in (10, 20)]
    assert np.all(np.abs(errors[1]) < 1.2e-2)
    assert np.all(order(errors) > 1.85)
    # a conductor inside the plane is the same as the wall of the plane
    np.testing.assert_allclose(hollow(10, phi, conductor=2)[0], errors[0], atol=1e-11)


def round_guide(cells, treated):
    """The cut-off wave numbers of TE11, TM01 and TE21 of a round guide, over the exact ones, with its wall
    cut out of the cells (the surface straight from one grid line to the next) or in steps."""
    radius = 1.0
    step = radius / cells
    u = v = np.arange(-cells - 2, cells + 3) * step + 0.31 * step      # the middle on no grid line

    def inside(low, across):
        """The part of a cell from ``low`` on that lies in the guide, along a line ``across`` from its
        middle."""
        half = np.sqrt(np.maximum(radius ** 2 - across ** 2, 0.0))
        return np.clip(np.minimum(low + step, half) - np.maximum(low, -half), 0.0, None) / step

    x, y = np.meshgrid(u[:-1], v[:-1], indexing="ij")
    along = np.stack([inside(x, y), inside(y, x), 1.0 * (np.hypot(x, y) < radius)])
    area = np.mean([inside(x, y + t * step) for t in (np.arange(500) + 0.5) / 500], axis=0)
    faces = np.stack([along[1], along[0], area])
    eps = [np.ones(along.shape[1:])] * 3
    k = 4.0
    exact = np.array([jnp_zeros(1, 1)[0], jn_zeros(0, 1)[0], jnp_zeros(2, 1)[0]])
    if treated:
        how = {"pec": list(along == 0), "cut": (along, np.where(faces > 0, np.maximum(faces, 1e-3), 1.0))}
    else:
        how = {"pec": list(along < 0.5)}
    modes = solve(u, v, eps, k * C0 / (2 * np.pi), num_modes=5, **how)
    kc = k * np.sqrt(1 - modes.n_eff.real ** 2)
    return np.array([kc[np.argmin(abs(kc - w))] / w - 1 for w in exact]), modes


def test_a_round_guide_with_its_wall_cut():
    """Exact: the zeros of the Bessel functions and their derivatives."""
    errors = [round_guide(cells, True)[0] for cells in (8, 16, 32)]
    assert np.all(np.abs(errors[1]) < 1.2e-3)
    assert np.all(order(errors[:2]) > 1.9) and np.all(order(errors[1:]) > 1.9)
    assert np.all(np.abs(round_guide(16, False)[0]) > 0.05)            # as the wall lies half a cell off
    modes = round_guide(16, True)[1]
    np.testing.assert_allclose(overlap(modes, modes.E, modes.H), np.eye(modes.num_modes), atol=1e-6)
    with pytest.raises(NotImplementedError, match="at an angle"):
        flat = [np.ones((4, 4))] * 3
        solve(np.arange(5.0), np.arange(5.0), flat, C0, cut=(flat, flat), angle_theta=0.1)


@pytest.mark.parametrize("freq", [1e12, 3e10, 1e9, 1e8])
def test_a_line_far_smaller_than_the_wavelength(freq):
    """A strip in a metal box full of one material: its index is that of the material, whatever the cells
    and the frequency. Here a cell is 1/300 to 1/3,000,000 of a wavelength."""
    lines = np.concatenate([np.arange(0, 30), 30 + 1.1 ** np.arange(12)]) * 1e-6
    shape = (lines.size - 1,) * 2
    metal = [np.zeros(shape, dtype=bool) for _ in range(3)]
    metal[0][8:18, 10] = metal[2][8:19, 10] = True                     # a strip of 10 cells, one line thick
    modes = solve(lines, lines, [np.full(shape, 4.0)] * 3, freq, pec=metal)
    assert abs(modes.n_eff[0] - 2.0) < 1e-5


def test_cut_off():
    """On a uniform grid the cut-off is known exactly: ``(2/h) sin(p pi / (2 N))`` in place of
    ``p pi / a``. TE10 is found just above it and refused just below."""
    n, a = 16, 22.86e-3
    u, v = np.linspace(0, a, n + 1), np.linspace(0, 0.4 * a, 7)
    eps = [np.ones((n, 6))] * 3
    cut = 2 * n / a * np.sin(np.pi / (2 * n)) * C0 / (2 * np.pi)
    modes = solve(u, v, eps, 1.001 * cut)
    assert modes.n_eff[0].real == pytest.approx(np.sqrt(1 - 1.001 ** -2), rel=1e-9)
    with pytest.raises(ValueError, match="only 0 of the"):
        solve(u, v, eps, 0.999 * cut)
    with pytest.raises(ValueError, match="only 1 of the"):
        solve(u, v, eps, 1.001 * cut, num_modes=2)


def fibre_index(radius, n1, n2, kind):
    """HE11, TE01 or TM01 of a step-index fibre (Snyder and Love, table 12-4)."""
    big_v = K0 * radius * np.sqrt(n1 ** 2 - n2 ** 2)
    order_ = 1 if kind == "HE" else 0

    def equation(x):
        w = np.sqrt(big_v ** 2 - x ** 2)
        core = jvp(order_, x) / (x * jv(order_, x))
        clad = kvp(order_, w) / (w * kv(order_, w))
        if kind == "TE":
            return core + clad
        if kind == "TM":
            return n1 ** 2 * core + n2 ** 2 * clad
        n = np.sqrt(n1 ** 2 - (x / (K0 * radius)) ** 2)
        return ((core + clad) * (core + (n2 / n1) ** 2 * clad)
                - (n / n1) ** 2 * (big_v / (x * w)) ** 4)

    x = np.linspace(0.05, big_v - 1e-3, 4000)
    y = np.array([equation(value) for value in x])
    # sign changes that are roots and not poles
    root = next(i for i in range(x.size - 1) if y[i] * y[i + 1] < 0 and abs(y[i]) + abs(y[i + 1]) < 1)
    return np.sqrt(n1 ** 2 - (brentq(equation, x[root], x[root + 1], xtol=1e-14) / (K0 * radius)) ** 2)


def round_core(u, v, radius, n1, n2, fine=12):
    """A round core whose samples are means over the cell around them."""
    def mean(x, y, at_x, at_y):
        out = np.zeros((x.size, y.size))
        for a in (np.arange(fine) + 0.5) / fine - 0.5:
            for b in (np.arange(fine) + 0.5) / fine - 0.5:
                out += np.hypot.outer(x + a * at_x, y + b * at_y) < radius
        return n2 ** 2 + (n1 ** 2 - n2 ** 2) * out / fine ** 2
    (uc, ul), (vc, vl) = positions(u), positions(v)
    hu, hv = u[1] - u[0], v[1] - v[0]
    return [mean(uc, vl, hu, hv), mean(ul, vc, hu, hv), mean(ul, vl, hu, hv)]


@pytest.mark.parametrize("kind, mirrors", [("HE", (-1, 1)), ("TE", (-1, -1)), ("TM", (1, 1))])
def test_step_index_fibre(kind, mirrors):
    """A quarter of the fibre between mirrors. The round surface leaves the modes first order."""
    radius, n1, n2 = 0.8e-6, 1.5, 1.0
    exact = fibre_index(radius, n1, n2, kind)
    errors = []
    for cells in (8, 32):
        x = np.arange(0, 4 * cells + 1) * radius / cells
        modes = solve(x, x, round_core(x, x, radius, n1, n2), FREQ, symmetry=mirrors)
        errors.append(modes.n_eff[0].real - exact)
    assert abs(errors[1]) < 1.6e-3
    assert abs(errors[1]) < 0.35 * abs(errors[0])


def test_degenerate_pair_and_mirrors():
    """HE11 of the whole fibre comes twice with one index, polarized along u and along v; a
    quarter of the plane gives the same mode with twice the field (1 W through the quarter)."""
    radius, cells = 0.8e-6, 8
    x = np.arange(-3 * cells, 3 * cells + 1) * radius / cells
    whole = solve(x, x, round_core(x, x, radius, 1.5, 1.0), FREQ, num_modes=2)
    assert whole.n_eff[0] == whole.n_eff[1]
    share = whole.te_fraction()
    assert share[0] > 0.9 and share[1] == pytest.approx(1.0 - share[0], abs=1e-9)
    np.testing.assert_allclose(overlap(whole, whole.E, whole.H), np.eye(2), atol=1e-10)
    np.testing.assert_allclose(whole.E[0, ..., 0], whole.E[1, ..., 1].T, atol=1e-7 * abs(whole.E).max())
    half = x[3 * cells:]
    for mode, mirrors in enumerate(((-1, 1), (1, -1))):
        quarter = solve(half, half, round_core(half, half, radius, 1.5, 1.0), FREQ, symmetry=mirrors)
        assert quarter.n_eff[0] == pytest.approx(whole.n_eff[mode], abs=1e-11)
        part = whole.E[:, 3 * cells:, 3 * cells:, mode]
        np.testing.assert_allclose(quarter.E[..., 0], 2.0 * part, atol=1e-7 * abs(part).max())


def test_bend_against_the_annulus():
    """An empty bend between two metal cylinders: Bessel functions of the order ``n k0 R``. The
    index does not depend on the side the centre of curvature is on."""
    k, r1, r2 = 2 * np.pi, 2.0, 3.2                 # wavelength 1 m
    middle = 0.5 * (r1 + r2)

    def exact(first, second):
        def equation(nu):
            return first(nu, k * r1) * second(nu, k * r2) - first(nu, k * r2) * second(nu, k * r1)
        nu = np.linspace(3.0, k * r2, 2000)
        y = np.array([equation(x) for x in nu])
        roots = [brentq(equation, nu[i], nu[i + 1], xtol=1e-13) for i in range(nu.size - 1)
                 if y[i] * y[i + 1] < 0]
        return roots[-1] / (k * middle)
    across, along = exact(jvp, yvp), exact(jv, yv)              # E radial; E along the axis
    errors = []
    for cells in (20, 40):
        u = np.linspace(r1, r2, cells + 1)
        eps = [np.ones((cells, 1))] * 3
        found = []
        for lines, radius in ((u, middle), (-u[::-1], -middle)):
            modes = solve(lines, [0.0, 1.0], eps, C0, num_modes=2, bend_radius=radius, bend_axis=1,
                          target_index=1.2)
            np.testing.assert_allclose(modes.te_fraction(), [1, 0], atol=1e-12)
            found.append(modes.n_eff.real)
        np.testing.assert_allclose(found[0], found[1], rtol=1e-12)
        errors.append(found[0] - [across, along])
    assert np.all(np.abs(errors[1]) < 2e-4)
    assert np.all(order(errors) > 1.9)


def test_bend_on_a_plane_beside_its_centre():
    """The same annulus, cut 0.8 m beside the centre: the guide crosses the plane at an angle and
    is bent, and the Bessel order ``n k0 R`` stays what it was."""
    k, r1, r2, beside = 2 * np.pi, 2.0, 3.2, 0.8

    def orders(cells, beside):
        low, high = np.sqrt(r1 ** 2 - beside ** 2), np.sqrt(r2 ** 2 - beside ** 2)
        middle = 0.5 * (low + high)
        radius = np.hypot(middle, beside)
        modes = solve(np.linspace(low, high, cells + 1), [0.0, 1.0], [np.ones((cells, 1))] * 3, C0,
                      num_modes=2, bend_radius=radius, bend_axis=1, target_index=1.2,
                      angle_theta=np.arctan2(beside, middle))
        assert np.all(np.abs(modes.n_eff.imag) < 1e-12)
        return modes.n_eff.real[np.argsort(-modes.te_fraction())] * k * radius
    exact = orders(640, 0.0)
    errors = [orders(cells, beside) - exact for cells in (40, 80)]
    assert np.all(np.abs(errors[1]) < 5e-3)
    assert np.all(order(errors) > 1.8)


def test_weak_loss_is_the_confinement_factor():
    """``Im n = c eps0 / (4 P) int Im(eps) |E|^2``, first-order perturbation, with the field of the
    lossless guide."""
    loss = 1e-5
    u, v, eps = strip()
    modes = solve(u, v, eps, FREQ, num_modes=2)
    lossy = solve(u, v, strip(core=SI2 + 1j * loss)[2], FREQ, num_modes=2)
    (du, lu), (dv, lv) = ((np.diff(x), 0.5 * (np.diff(x) + np.append(0.0, np.diff(x)[:-1])))
                          for x in (u, v))
    areas = np.outer(du, lv), np.outer(lu, dv), np.outer(lu, lv)
    estimate = sum(np.einsum("ij,ijm->m", area * loss * (part == SI2), np.abs(e) ** 2)
                   for area, part, e in zip(areas, eps, modes.E)) * C0 * EPS0 / 4
    np.testing.assert_allclose(lossy.n_eff.imag, estimate, rtol=1e-6)
    np.testing.assert_allclose(lossy.n_eff.real, modes.n_eff.real, rtol=1e-9)


# ---------------------------------------------------------------- the equations of the Yee grid


def yee_residual(modes: Modes, eps, dead, mode, dw, radius=None):
    """The largest residual of the six difference equations of the time stepping for the mode as a
    wave ``exp(+-i k w)`` on a grid of the cell size ``dw`` along w, one equation at a time and
    straight from the staggered grid. In a bend the edges along w have the length
    ``dw (1 + (u - u0) / radius)``. Relative to the largest ``w mu0 H`` and ``w eps0 eps E``."""
    omega = 2 * np.pi * modes.freq
    n = modes.n_eff[mode] * (1 if modes.direction == "+" else -1)
    k = 2 / dw * np.arcsin(n * omega / C0 * dw / 2 + 0j)       # the wave the differences advance
    half = np.exp(0.5j * k * dw)                              # half a cell along w
    u, v = modes.u, modes.v
    nu, nv = u.size - 1, v.size - 1
    e = np.zeros((3, nu + 1, nv + 1), dtype=complex)          # the last lines are walls
    e[:, :nu, :nv] = modes.E[..., mode]
    h = modes.H[..., mode]
    middle = 0.5 * (u[0] + u[-1])

    def c(x):
        return 1.0 if radius is None else 1.0 + (x - middle) / radius

    faraday, ampere, size_h, size_e = [], [], 0.0, 0.0
    for i in range(nu):
        for j in range(nv):
            du, dv, uc = u[i + 1] - u[i], v[j + 1] - v[j], 0.5 * (u[i] + u[i + 1])
            step = (half - 1 / half) / dw                     # difference across one cell of w
            cu, cc = c(u[i]), c(uc)
            faraday += [
                cu * (e[2, i, j + 1] - e[2, i, j]) / dv - step * e[1, i, j]
                - 1j * omega * MU0 * cu * h[0, i, j],
                step * e[0, i, j] - (c(u[i + 1]) * e[2, i + 1, j] - cu * e[2, i, j]) / du
                - 1j * omega * MU0 * cc * h[1, i, j],
                (e[1, i + 1, j] - e[1, i, j]) / du - (e[0, i, j + 1] - e[0, i, j]) / dv
                - 1j * omega * MU0 * h[2, i, j]]
            size_h = max(size_h, omega * MU0 * np.abs(h[:, i, j]).max())
            size_e = max(size_e, *(omega * EPS0 * abs(eps[p][i, j] * e[p, i, j]) for p in range(3)))
            left = (u[i + 1] - u[i - 1]) / 2 if i else np.inf
            below = (v[j + 1] - v[j - 1]) / 2 if j else np.inf
            if j and not dead[0][i, j]:
                ampere.append(cc * (h[2, i, j] - h[2, i, j - 1]) / below - step * h[1, i, j]
                              + 1j * omega * EPS0 * cc * eps[0][i, j] * e[0, i, j])
            if i and not dead[1][i, j]:
                ampere.append(step * h[0, i, j]
                              - (cc * h[2, i, j] - c(0.5 * (u[i] + u[i - 1])) * h[2, i - 1, j]) / left
                              + 1j * omega * EPS0 * cu * eps[1][i, j] * e[1, i, j])
            if i and j and not dead[2][i, j]:
                ampere.append((h[1, i, j] - h[1, i - 1, j]) / left - (h[0, i, j] - h[0, i, j - 1]) / below
                              + 1j * omega * EPS0 * eps[2][i, j] * e[2, i, j])
    return np.abs(faraday).max() / size_h, np.abs(ampere).max() / size_e


@pytest.mark.parametrize("case", ["lossless", "backward", "lossy", "metal", "conductor", "bend"])
def test_modes_solve_the_equations_of_the_grid(case):
    u, v, eps = strip()
    none = [np.zeros(eps[0].shape, dtype=bool)] * 3
    dead, radius, options = none, None, {}
    if case == "backward":
        options = {"direction": "-"}
    elif case == "lossy":
        eps = strip(core=SI2 + 0.5j, clad=OX2 + 0.01j)[2]
    elif case == "metal":
        eps = strip(core=-20.0 + 1.0j)[2]
        options = {"target_index": 1.8}
    elif case == "conductor":
        # a sheet beside the core. Its samples are not a whole number of cells: Eu and Ev end at
        # other places than Ew, as they do where a surface runs between a line and a cell centre
        dead = [part == 0.0 for part in sampled(u, v, lambda x, y: 1.0 - (
            (x > 0.3e-6) & (x < 0.64e-6) & (abs(y) < 0.13e-6)))]
        assert len({int(part.sum()) for part in dead}) > 1
        options = {"pec": dead}
    elif case == "bend":
        radius = 3e-6
        options = {"bend_radius": radius, "bend_axis": 1}
    modes = solve(u, v, eps, FREQ, num_modes=3, **options)
    for part, field in zip(dead, modes.E):
        assert np.all(field[part] == 0.0)
    assert np.all(modes.E[1:, 0] == 0.0) and np.all(modes.E[::2, :, 0] == 0.0)        # the walls
    for mode in range(3):
        assert max(yee_residual(modes, eps, dead, mode, 40e-9, radius)) < 2e-11


# ------------------------------------------------------------------------ relations between modes


@pytest.mark.parametrize("options", [{}, {"bend_radius": -4e-6, "bend_axis": 1},
                                     {"angle_theta": 0.3, "angle_phi": 0.7},
                                     {"angle_theta": 0.2, "bend_radius": 5e-6, "bend_axis": 0}])
def test_power_and_orthogonality(options):
    u, v, eps = strip()
    forward = solve(u, v, eps, FREQ, num_modes=4, **options)
    backward = solve(u, v, eps, FREQ, num_modes=4, direction="-", **options)
    np.testing.assert_allclose(backward.n_eff, forward.n_eff, atol=1e-10)
    assert np.all(np.diff(forward.n_eff.real) < 0.0)
    for one, other in ((forward, backward), (backward, forward)):
        np.testing.assert_allclose(overlap(one, one.E, one.H), np.eye(4), atol=1e-9)
        np.testing.assert_allclose(overlap(one, other.E, other.H), 0.0, atol=1e-9)
    # a mixture is taken apart again
    a, b = np.array([0.3, 1j, -0.2, 0.5 + 0.1j]), np.array([0.1j, 0.4, 0.7, -0.6])
    e, h = forward.E @ a + backward.E @ b, forward.H @ a + backward.H @ b
    np.testing.assert_allclose(overlap(forward, e, h), a, atol=1e-9)
    np.testing.assert_allclose(overlap(backward, e, h), b, atol=1e-9)


def test_reversed_is_the_backward_mode():
    u, v, eps = strip(core=SI2 + 0.3j)
    for options in ({}, {"bend_radius": 4e-6, "bend_axis": 1}):
        forward = solve(u, v, eps, FREQ, num_modes=2, **options)
        backward = solve(u, v, eps, FREQ, num_modes=2, direction="-", **options)
        np.testing.assert_array_equal(forward.reversed().E, backward.E)
        np.testing.assert_array_equal(forward.reversed().H, backward.H)
        assert backward.direction == "-" and np.all(backward.n_eff.imag > 0.0)


def test_lossy_modes_are_orthogonal_without_the_conjugate():
    u, v, eps = strip(core=SI2 + 1.0j)
    modes = solve(u, v, eps, FREQ, num_modes=3)
    back = modes.reversed()
    np.testing.assert_allclose(overlap(modes, modes.E, modes.H, conjugate=False), np.eye(3), atol=1e-9)
    np.testing.assert_allclose(overlap(modes, back.E, back.H, conjugate=False), 0.0, atol=1e-9)
    assert np.abs(overlap(modes, modes.E, modes.H) - np.eye(3)).max() > 1e-4


def test_phase_and_repeatability():
    u, v, eps = strip()
    first, second = (solve(u, v, eps, FREQ, num_modes=3) for _ in range(2))
    for name in ("n_eff", "E", "H"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    for mode in range(3):
        transverse = first.E[:2, ..., mode].ravel()
        peak = transverse[np.argmax(np.abs(transverse) > (1 - 1e-6) * np.abs(transverse).max())]
        assert peak.imag == pytest.approx(0.0, abs=1e-12 * abs(peak)) and peak.real > 0.0


def test_a_large_plane_is_solved_the_same_way(monkeypatch):
    """Only the time depends on how the columns of a large matrix are taken together."""
    u, v, eps = strip()
    usual = solve(u, v, eps, FREQ, num_modes=3)
    monkeypatch.setattr("openem.waveguide.LARGE", 0)
    large = solve(u, v, eps, FREQ, num_modes=3)
    np.testing.assert_allclose(large.n_eff, usual.n_eff, rtol=1e-12)
    np.testing.assert_allclose(large.E, usual.E, atol=1e-9 * abs(usual.E).max())


@pytest.mark.parametrize("options", [{}, {"direction": "-"}, {"bend_radius": 3e-6, "bend_axis": 1},
                                     {"angle_theta": 0.3, "angle_phi": 0.4}, {"pml": (5, 4)}])
def test_group_index(options):
    """Against the difference quotient of ``n freq`` with a dispersive, lossy core."""
    slope = (0.8 + 0.05j) / FREQ

    def modes_at(freq, **more):
        core = SI2 + 0.1j + slope * (freq - FREQ)
        u, v, eps = strip(core=core)
        slopes = [slope * (part == core) for part in eps]
        return solve(u, v, eps, freq, num_modes=2, **options, **more, **(
            {"deps_dfreq": slopes} if more else {}))
    step = 1e-4 * FREQ
    low, high = modes_at(FREQ - step), modes_at(FREQ + step)
    quotient = (high.n_eff * high.freq - low.n_eff * low.freq) / (2 * step)
    np.testing.assert_allclose(modes_at(FREQ, group_index=True).group_index, quotient.real, rtol=2e-7)


def test_effective_area():
    """A field that is one half sine across a metal guide: ``(4/3) a b`` for TE10."""
    _, modes = hollow(20)
    assert modes.effective_area()[0] == pytest.approx(22.86e-3 * 10.16e-3 / 1.5, rel=5e-3)


def test_absorbing_cells_take_the_leakage_of_a_bend():
    """A layer of 1 um and index 1.7 in a surrounding of 1.6, bent to 20 um, at 1.3 um: it
    radiates. The number is the root of the dispersion relation with Bessel and Hankel functions
    of complex order (Hiremath et al., Opt. Quantum Electron. 37, 37, 2005), found with mpmath."""
    exact, radius, thickness = 1.67285886122 + 0.00680898706978j, 20e-6, 1e-6
    errors = []
    for cells in (15, 30):
        absorber = 2 * cells
        u = np.arange(-5 * cells // 2 - absorber, 4 * cells + absorber + 1) * thickness / cells
        u = u - u[0] - thickness * (5 * cells // 2 + absorber) / cells
        eps = slab(u, thickness, 1.7 ** 2, 1.6 ** 2)
        middle = radius + 0.5 * (u[0] + u[-1])
        modes = solve(u, [0.0, 1e-6], eps, C0 / 1.3e-6, pml=(absorber, 0), bend_radius=middle,
                      bend_axis=1, target_index=1.673 * radius / middle)
        errors.append(modes.n_eff[0] * middle / radius - exact)
    assert abs(errors[1]) < 2e-5
    assert order(errors) > 1.8


def test_modes_of_the_absorber_are_left_out():
    """Around index 2.4 the absorbing cells of this plane have dozens of modes of their own."""
    u, v, eps = strip(60, 46)
    closed, lossy = (solve(u, v, eps, FREQ, num_modes=2, pml=pml) for pml in ((0, 0), (8, 8)))
    np.testing.assert_allclose(lossy.n_eff, closed.n_eff, atol=3e-3)
    assert abs(lossy.n_eff[0] - closed.n_eff[0]) < 5e-5


# ----------------------------------------------------------------------------------------- errors


def test_what_an_angle_does_not_allow():
    u, v, eps = strip()
    modes = solve(u, v, eps, FREQ, angle_theta=0.2)
    with pytest.raises(NotImplementedError, match="other direction"):
        modes.reversed()
    with pytest.raises(NotImplementedError, match="normal to the plane"):
        overlap(modes, modes.E, modes.H, conjugate=False)


def test_errors():
    u, v, eps = strip()

    def refused(match, *args, error=ValueError, **options):
        with pytest.raises(error, match=match):
            solve(*(args or (u, v, eps, FREQ)), **options)
    refused("three arrays of the shape", u, v, eps[:2], FREQ)
    refused("three arrays of the shape", u, v, [part[1:] for part in eps], FREQ)
    refused("increasing", u[::-1], v, eps, FREQ)
    refused("frequency", u, v, eps, 0.0)
    refused("finite and not zero", u, v, [eps[0], eps[1], 0.0 * eps[2]], FREQ)
    refused("direction", direction="forward")
    refused("num_modes", num_modes=0)
    refused("target_index", target_index=-1.0)
    refused("symmetry along u", symmetry=(2, 0))
    refused("absorbing cells", pml=(18, 0))
    refused("bend_axis", bend_radius=5e-6)
    refused("without bend_radius", bend_axis=1)
    refused("centre of curvature", bend_radius=0.8e-6, bend_axis=1)
    refused("fewer absorbing cells", bend_radius=1e-6, bend_axis=1, pml=(12, 0))
    refused("no mirror symmetry", bend_radius=5e-6, bend_axis=1, symmetry=(1, 0))
    refused("no mirror symmetry", angle_theta=0.1, symmetry=(1, 0))
    refused("angle_theta", angle_theta=np.pi / 2)
    refused("boolean", pec=[np.zeros_like(part) for part in eps])
    refused("deps_dfreq", group_index=True, deps_dfreq=[np.zeros(3)] * 3)
    refused("target_index", u, v, [-10.0 * part for part in eps], FREQ)
    refused("propagate", num_modes=60)


# --------------------------------------------------------------------------- side by side


def test_against_the_mode_solver_of_tidy3d():
    """The same samples of the materials, taken from the simulation, give the same modes. The
    fields of ``ModeSolver`` are larger: it takes the power from an H that is the mean of the two
    half cells beside the plane, a factor ``cos(n k0 dx / 2)``."""
    td = pytest.importorskip("tidy3d")
    from tidy3d.plugins.mode import ModeSolver

    um, h, freq = 1e-6, 0.04, td.C_0 / 1.55
    before = td.config.simulation.use_local_subpixel
    td.config.simulation.use_local_subpixel = False
    try:
        core = td.Structure(geometry=td.Box(size=(td.inf, 0.5, 0.22)),
                            medium=td.Medium(permittivity=SI2))
        sim = td.Simulation(size=(1, 4, 4), medium=td.Medium(permittivity=OX2), structures=[core],
                            grid_spec=td.GridSpec.uniform(h), run_time=1e-13)
        solver = ModeSolver(simulation=sim, plane=td.Box(size=(0, 2.4, 1.6)), freqs=[freq],
                            mode_spec=td.ModeSpec(num_modes=3), colocate=False,
                            use_colocated_integration=False)
        data = solver.solve()
        grid = solver.grid_snapped
        rows, columns = (np.flatnonzero(np.abs(lines) < limit + 1e-6) for lines, limit in (
            (grid.boundaries.y, 1.2), (grid.boundaries.z, 0.8)))
        inside = np.ix_(rows[:-1], columns[:-1])
        eps = [np.asarray(sim.epsilon_on_grid(grid, key, freq))[0].real[inside]
               for key in ("Ey", "Ez", "Ex")]
    finally:
        td.config.simulation.use_local_subpixel = before
    modes = solve(grid.boundaries.y[rows] * um, grid.boundaries.z[columns] * um, eps, freq, num_modes=3)
    np.testing.assert_allclose(modes.n_eff, data.n_complex.values.ravel(), atol=1e-10)
    for mode in range(3):
        theirs = np.stack([getattr(data, key).values[0, ..., 0, mode][inside]
                           for key in ("Ey", "Ez", "Ex", "Hy", "Hz", "Hx")]) / um
        ours = np.concatenate([modes.E[..., mode], modes.H[..., mode]])
        larger = 1.0 / np.sqrt(np.cos(modes.n_eff[mode].real * K0 * h * um / 2))
        for part in (slice(0, 3), slice(3, 6)):
            product = np.vdot(ours[part], theirs[part])
            size = np.linalg.norm(ours[part]) * np.linalg.norm(theirs[part])
            assert abs(product) / size == pytest.approx(1.0, abs=1e-12)
            assert abs(product) / np.linalg.norm(ours[part]) ** 2 == pytest.approx(larger, rel=1e-8)
