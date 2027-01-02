# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The whole permittivity tensor of the cells that a slanted surface cuts (openem/slanted.py)."""

import dataclasses

import numpy as np
import pytest

from openem import cpml, cpu_solver, serialize, slanted
from openem.grid import Axis
from openem.mixing import Box, Cylinder, Lattice, Layer, Prism, SlantedPrism, Sphere, mix
from openem.model import TensorEps

from test_cpu_solver import _box

sp = pytest.importorskip("scipy.sparse")
sla = pytest.importorskip("scipy.sparse.linalg")
optimize = pytest.importorskip("scipy.optimize")


def _grid(edges, bounds=("Periodic",) * 3):
    return [Axis(np.asarray(e, dtype=float), b, b) for e, b in zip(edges, bounds)]


def _entries(layers, eps, axes, bloch=(0.0, 0.0, 0.0)):
    """The diagonal of K for the three components, and the couplings (:func:`openem.slanted.couple`)."""
    periodic = tuple(a.is_periodic for a in axes)
    magnetic = tuple(a.boundary_lo == "PMCBoundary" for a in axes)
    lattices = [Lattice([a.edges for a in axes], c, periodic, magnetic=magnetic) for c in range(3)]
    plain = [1.0 / np.real(mix(lat, layers, n_media=len(eps)).epsilon(eps)).reshape(-1) for lat in lattices]
    rows = [slanted.inverse_rows(lat, layers, eps) for lat in lattices]
    for c, r in enumerate(rows):
        plain[c][r.cells] = r.row[:, c]
    return plain, slanted.couple(rows, lambda c, cells: plain[c][cells], axes, bloch)


def _update(edges, layers, eps, axes=None, bloch=(0.0, 0.0, 0.0)):
    """``(K, n)``: the whole matrix E = K D of the update, and how many entries have couplings."""
    axes = axes or _grid(edges)
    plain, (comp, cell, own, near) = _entries(layers, eps, axes, bloch)
    size, shape = plain[0].size, tuple(a.n for a in axes)
    tables = [a.index_tables(bloch_k=k) if k else a.index_tables() for a, k in zip(axes, bloch)]
    out = [sp.diags(np.concatenate(plain))]
    for c in range(3):
        mine = comp == c
        at = np.stack(np.unravel_index(cell[mine], shape), axis=1)
        other, where, _ = slanted.neighbours(at, c, tables)
        for j, b in enumerate(other):
            mask = np.ones(len(at), dtype=complex)
            if j % 4 >= 2:
                mask = mask * tables[c]["mnx"][at[:, c]]
            if j % 2:
                mask = mask * tables[b]["mpv"][at[:, b]]
            q = b * size + np.ravel_multi_index(tuple(where[:, j].T), shape)
            out.append(sp.csr_matrix((near[mine, j] * mask, (c * size + cell[mine], q)),
                                     (3 * size, 3 * size)))
    return sum(out).tocsr(), comp.size


def _plate(normal, thick, far=9.0):
    """A plate about the origin in the xy plane, without end along z."""
    n = np.asarray(normal) / np.linalg.norm(normal)
    t = np.array([-n[1], n[0]])
    return Prism([s * thick / 2 * n + e * far * t for s, e in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                 2, -np.inf, np.inf)


def _exact(eps, thick, along):
    """The lowest guided wave of plates at unit distance, H along them: its frequency (c = 1) for the
    wave number ``along``, from the fields of the layers."""
    def f(w):
        k1, k2 = np.sqrt(complex(eps * w * w - along ** 2)), np.sqrt(complex(w * w - along ** 2))
        r = k1 / (eps * k2)
        return (np.cos(k1 * thick) * np.cos(k2 * (1 - thick))
                - 0.5 * (r + 1 / r) * np.sin(k1 * thick) * np.sin(k2 * (1 - thick)) - 1).real
    w = np.linspace(along / np.sqrt(eps) * 1.0001, along * 0.9999, 2000)
    v = [f(x) for x in w]
    i = next(i for i in range(len(w) - 1) if v[i] * v[i + 1] < 0)
    return optimize.brentq(f, w[i], w[i + 1], xtol=1e-14)


def _frequency(crossings, per_unit, shift, eps=12.0, thick=0.5, along=2 * np.pi * 0.25, cross=True):
    """The same from the grid. The plates are turned so that ``crossings`` of them cut the two sides of the
    square unit cell."""
    m = np.asarray(crossings, dtype=float)
    side = np.hypot(*m)
    n = int(round(per_unit * side))
    edges = [np.linspace(0, side, n + 1)] * 2 + [np.array([0.0, 1.0])]
    normal = m / side
    tangent = np.array([-normal[1], normal[0]])
    plates = []
    for k in range(-int(m.sum()) - 1, int(m.sum()) + 2):
        p = _plate(normal, thick)
        p.vertices = p.vertices + (k + shift / per_unit) * normal
        plates.append(Layer(Prism(p.vertices, 2, -np.inf, np.inf), 1))
    bloch = tuple(along * tangent * side / (2 * np.pi)) + (0.0,)
    axes = [Axis(e, b, b) for e, b in zip(edges, ("BlochBoundary", "BlochBoundary", "Periodic"))]
    k_matrix, coupled = _update(edges, plates, [1.0, eps], axes, bloch)
    if not cross:
        k_matrix = sp.diags(np.concatenate([1 / np.real(mix(Lattice(edges, c, (True,) * 3), plates,
                                                            n_media=2).epsilon([1.0, eps])).reshape(-1)
                                            for c in range(3)])).tocsr()
    size, h = n * n, side / n
    tables = [a.index_tables(bloch_k=k) if k else a.index_tables() for a, k in zip(axes, bloch)]
    ahead = []
    for d in range(2):
        at = np.stack(np.unravel_index(np.arange(size), (n, n)), axis=1)
        mask = tables[d]["mnx"][at[:, d]]
        at[:, d] = tables[d]["nxt"][at[:, d]]
        ahead.append((sp.csr_matrix((mask, (np.arange(size), at[:, 0] * n + at[:, 1])), (size, size))
                      - sp.identity(size)) / h)
    curl = sp.hstack([ahead[1], -ahead[0]]).tocsr()           # of E onto Hz; its adjoint is that of Hz
    matrix = curl @ k_matrix[:2 * size][:, :2 * size] @ curl.conj().T
    exact = _exact(eps, thick, along)
    found = sla.eigsh(matrix.tocsc(), 1, sigma=exact ** 2, return_eigenvectors=False)
    return float(np.sqrt(found[0]) / exact - 1), coupled


# The last case is 6.0e-4 off. Its walls cut cells at the edge of the period, which are held in two halves and
# put together as layers; 3.5e-4 came out while a half that no wall cuts counted as empty, which was wrong.
@pytest.mark.parametrize("crossings, worst", [((2, 1), 4e-4), ((1, 1), 2e-3), ((3, 1), 7e-4)])
def test_guided_wave_in_turned_plates(crossings, worst):
    """Against the exact frequency, with the plates at four places on the grid: below a third of what the
    diagonal alone leaves."""
    off = []
    for cross in (True, False):
        found = [_frequency(crossings, 20, shift, cross=cross) for shift in (0.03, 0.28, 0.53, 0.78)]
        off.append(np.array([f[0] for f in found]))
        assert min(f[1] for f in found) > 0
    assert np.abs(off[0]).max() < worst
    assert abs(off[0].mean()) < abs(off[1].mean()) / 3


def test_error_falls_with_the_square_of_the_cell():
    coarse, fine = (np.mean([_frequency((1, 1), n, s)[0] for s in (0.03, 0.53)]) for n in (10, 20))
    assert abs(fine) < abs(coarse) / 3


def test_plates_along_the_grid_keep_the_diagonal_rule():
    edges = [np.linspace(0, 1, 11)] * 3
    k, coupled = _update(edges, [Layer(_plate((1, 0), 0.43), 1)], [1.0, 12.0])
    assert coupled == 0
    assert (k - sp.diags(k.diagonal())).nnz == 0


BODIES = {
    "ball": [Layer(Sphere((0.52, 0.47, 0.49), 0.31), 1)],
    "ring": [Layer(Cylinder((0.5, 0.5, 0.5), 0.37, 2, 0.24, 0.71), 1),
             Layer(Cylinder((0.5, 0.5, 0.5), 0.21, 2, -1.0, 2.0), 0)],
    "trapeze on a slab": [
        Layer(Box((-9, -9, -9), (9, 9, 0.33)), 2),
        Layer(SlantedPrism([(0.2, -9), (0.8, -9), (0.8, 9), (0.2, 9)],
                           [(0.3, -8.9), (0.7, -8.9), (0.7, 8.9), (0.3, 8.9)], 2, 0.33, 0.68), 1)],
    "two balls that touch": [Layer(Sphere((0.36, 0.5, 0.5), 0.2), 1), Layer(Sphere((0.7, 0.5, 0.5), 0.2), 2)],
}


@pytest.mark.parametrize("name", BODIES)
@pytest.mark.parametrize("eps", [2.0, 12.0, 100.0])
def test_the_update_keeps_an_energy_and_stays_positive(name, eps):
    """On a grid with steps that vary: with the volumes of the cells K is symmetric, and its eigenvalues lie
    above zero and not far beyond the inverse permittivities at hand."""
    edges = [np.sort(np.r_[0, 1, np.linspace(0.07, 0.93, 11) + 0.02 * np.sin(np.arange(11) + d)])
             for d in range(3)]
    axes = _grid(edges)
    k, coupled = _update(edges, BODIES[name], [1.0, eps, 2.1], axes)
    assert coupled > 0
    step, dual = [a.dl for a in axes], [a.dl_dual for a in axes]
    volume = np.concatenate([np.einsum("i,j,k->ijk", *((step if d == c else dual)[d] for d in range(3)))
                             .ravel() for c in range(3)])
    root = sp.diags(np.sqrt(volume)) @ k.real @ sp.diags(1 / np.sqrt(volume))
    assert abs(root - root.T).max() < 1e-12
    low = sla.eigsh(root, 1, which="SA", return_eigenvectors=False)[0]
    high = sla.eigsh(root, 1, which="LA", return_eigenvectors=False)[0]
    assert low > 0
    assert high < 1.3


def test_a_cell_in_three_parts():
    """A slanted wall that ends on a slab: the cell is a layer of the slab under two media apart."""
    edges = [np.array([0.0, 1.0, 2.0, 3.0])] * 3
    lat = Lattice(edges, 2)                                   # Ez: lines along x and y, the middle along z
    wall = _plate((1, 2), 200.0, 400.0)
    wall = Prism(wall.vertices + 100 * np.array([1, 2]) / np.sqrt(5) + [1.0, 1.0], 2, 1.4, np.inf)
    rows = slanted.inverse_rows(lat, [Layer(Box((-99, -99, -99), (99, 99, 1.4)), 2), Layer(wall, 1)],
                                [1.0, 12.0, 2.0])
    row = rows.row[rows.cells == np.ravel_multi_index((1, 1, 1), lat.shape)][0]
    # the wall goes through the middle of the cell: half air, half the plate, above 0.4 of the slab
    n = np.array([1, 2, 0]) / np.sqrt(5)
    upper = 6.5 * np.eye(3) + (1 / (0.5 * (1 + 1 / 12)) - 6.5) * np.outer(n, n)
    np.testing.assert_allclose(row, [0, 0, 0.4 / 2.0 + 0.6 / upper[2, 2]], atol=1e-9)


def _diagonals(edges, layers, eps):
    """The diagonal permittivity of the three components, by the usual rule and with the cells of
    :func:`openem.slanted.inverse_rows` in it."""
    shape = tuple(len(e) - 1 for e in edges)
    plain, ours = [], []
    for c in range(3):
        lat = Lattice(edges, c)
        plain.append(np.real(mix(lat, layers, n_media=len(eps)).epsilon(eps)).reshape(shape))
        rows = slanted.inverse_rows(lat, layers, eps)
        ours.append(plain[-1].copy())
        ours[-1].reshape(-1)[rows.cells] = 1.0 / rows.row[:, c]
    return plain, ours


def _foot_of_a_wall(eps):
    """The static fields where a wall between the media 2 and 0 stands upright on the medium 1: potentials
    r^nu f(theta), for the two lowest exponents nu: ``[(nu, potential(y, z)), ...]``."""
    parts = [(0.0, np.pi / 2, eps[2]), (np.pi / 2, np.pi, eps[0]), (np.pi, 2 * np.pi, eps[1])]

    def step(nu, angle, e):                                   # carries f and eps f' / nu through an angle
        c, s = np.cos(nu * angle), np.sin(nu * angle)
        return np.array([[c, s / e], [-e * s, c]])

    def once_around(nu):
        m = np.eye(2)
        for lo, hi, e in parts:
            m = step(nu, hi - lo, e) @ m
        return m - np.eye(2)

    def potential(nu, y, z):
        r, angle = np.hypot(y, z), np.arctan2(z, y) % (2 * np.pi)
        u, out = np.linalg.svd(once_around(nu))[2][1], np.zeros_like(r)
        for lo, hi, e in parts:
            here = (angle >= lo) & (angle <= hi)
            f = u[0] * np.cos(nu * (angle - lo)) + u[1] / e * np.sin(nu * (angle - lo))
            out[here] = (r ** nu * f)[here]
            u = step(nu, hi - lo, e) @ u
        return out

    at = np.linspace(0.05, 1.98, 400)
    value = [np.linalg.det(once_around(v)) for v in at]
    found = [optimize.brentq(lambda v: np.linalg.det(once_around(v)), at[i], at[i + 1])
             for i in range(len(at) - 1) if value[i] * value[i + 1] < 0]
    return [(nu, lambda y, z, nu=nu: potential(nu, y, z)) for nu in found[:2]]


def _static_error(eps, n, shift, lift, potential, rule):
    """How far the potential inside a square of ``n`` by ``n`` cells around the foot of the wall is from the
    exact one, whose values stand on the edge: root mean square, over the range of the values."""
    h = 2.0 / n
    y, z = ((np.arange(n + 2) - n // 2 + s) * h for s in (shift, lift))
    layers = [Layer(Box((-99, -99, -99), (99, 99, 0)), 1), Layer(Box((-99, 0, 0), (99, 99, 99)), 2)]
    e = _diagonals([np.array([0.0, h]), y, z], layers, eps)[rule]
    d = sp.diags([-1.0, 1.0], [0, 1], (n, n + 1))
    along_y, along_z = sp.kron(d, sp.identity(n + 1)), sp.kron(sp.identity(n + 1), d)
    matrix = (along_y.T @ sp.diags(e[1][0, :n, :].ravel()) @ along_y
              + along_z.T @ sp.diags(e[2][0, :, :n].ravel()) @ along_z).tocsr()
    exact = potential(*np.meshgrid(y[:-1], z[:-1], indexing="ij"))
    inner = np.zeros(exact.shape, dtype=bool)
    inner[1:-1, 1:-1] = True
    i, o = np.flatnonzero(inner), np.flatnonzero(~inner)
    found = sla.spsolve(matrix[i][:, i].tocsc(), -matrix[i][:, o] @ exact.ravel()[o])
    return np.sqrt(np.mean((found - exact.ravel()[i]) ** 2)) / np.ptp(exact)


@pytest.mark.parametrize("lift", [0.0, 0.3])
@pytest.mark.parametrize("core", [2.0, 3.48])
def test_static_field_at_the_foot_of_an_upright_wall(core, lift):
    """Three media in one cell, against the closed form, with the wall at three places on the grid and the
    substrate on a grid line or off it. The usual rule is off by the first order in the cell size, the layers
    by the order that the field itself allows."""
    eps = [1.0, 1.444 ** 2, core ** 2]
    for nu, potential in _foot_of_a_wall(eps):
        error = np.array([[np.mean([_static_error(eps, n, shift, lift, potential, rule)
                                    for shift in (0.01, 0.37, 0.71)]) for n in (16, 32)] for rule in (0, 1)])
        assert np.all(error[1] < error[0] / 2)
        assert error[1, 1] < error[1, 0] * 1.1 / 2 ** min(2 * nu, 2)


def test_the_axes_are_alike():
    """The foot of a wall turned to the other axes gives the same numbers: which faces are joined first goes
    by the faces, not by the names of the axes."""
    lo = [-9, -9, -9]
    edges = [np.linspace(0, 1, 6), np.linspace(0, 1, 8), np.linspace(0, 1, 9)]
    first = None
    for turn in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)):
        slab = Box(*(np.array(v, dtype=float)[list(turn)] for v in (lo, [9, 9, 0.43])))
        guide = Box(*(np.array(v, dtype=float)[list(turn)] for v in ([-9, 0.31, 0.43], [9, 9, 9])))
        _, ours = _diagonals([edges[t] for t in turn], [Layer(slab, 1), Layer(guide, 2)], [1.0, 2.1, 12.0])
        back = [np.transpose(ours[turn.index(c)], [turn.index(d) for d in range(3)]) for c in range(3)]
        first = first or back
        for one, other in zip(first, back):
            np.testing.assert_allclose(one, other, rtol=1e-12)


def test_layers_along_the_grid():
    """Parallel films, three media in one cell: across them E follows the widths of the films in the cell, and
    along them D does. More films in a cell than are kept apart stay with the usual rule."""
    edges = [np.linspace(0, 1, 9)] * 3                        # the cell of Ez from 0.375 to 0.5
    films = [Layer(Box((-9, -9, -9), (9, 9, 0.41)), 1), Layer(Box((-9, -9, 0.41), (9, 9, 0.44)), 2)]
    _, ours = _diagonals(edges, films, [1.0, 2.1, 12.0])
    np.testing.assert_allclose(ours[2][:, :, 3], 0.125 / (0.035 / 2.1 + 0.03 / 12 + 0.06), rtol=1e-12)
    np.testing.assert_allclose(ours[0][:, :, 3], (0.0975 * 2.1 + 0.0275 * 12) / 0.125, rtol=1e-12)
    many = [Layer(Box((-9, -9, 0.38 + 0.02 * i), (9, 9, 0.39 + 0.02 * i)), 1 + i % 2) for i in range(5)]
    plain, ours = _diagonals(edges, many, [1.0, 2.1, 12.0])
    np.testing.assert_array_equal(plain[2][:, :, 3], ours[2][:, :, 3])


def test_a_cell_held_in_two_halves():
    """A bar in a periodic cell, and the same one moved by half a period: a cell on the first grid line, held
    in two halves of which the wall may cut one only, has what it has in the middle of the grid."""
    n, h = 20, 0.1
    bar = np.array([[0.03, 0.33], [0.53, 0.43], [0.55, 0.97], [0.11, 0.88]])
    edges = [np.arange(n + 1) * h] * 2 + [np.array([0.0, h])]
    for eps in ([1.0, 12.0], [12.0, 1.0]):
        for c in (0, 1):
            full = []
            for move in (0.0, n * h / 2):
                layers = [Layer(Prism(bar + [move + i * n * h, j * n * h], 2, -5.0, 5.0), 1)
                          for i in (-1, 0, 1) for j in (-1, 0, 1)]
                rows = slanted.inverse_rows(Lattice(edges, c, (True,) * 3), layers, eps)
                full.append(np.zeros((n, n)))
                full[-1].reshape(-1)[rows.cells] = rows.row[:, c]
            assert np.abs(np.roll(full[0], n // 2, axis=0) - full[1]).max() < 0.025


def test_media_left_out():
    edges = [np.linspace(0, 1, 9)] * 3
    ball = [Layer(Sphere((0.5, 0.5, 0.5), 0.3), 1)]
    assert slanted.inverse_rows(Lattice(edges, 0), ball, [1.0, 4.0]).cells.size
    assert not slanted.inverse_rows(Lattice(edges, 0), ball, [1.0, np.nan]).cells.size
    covered = [*ball, Layer(Sphere((0.5, 0.5, 0.5), 0.35), 2)]
    assert slanted.inverse_rows(Lattice(edges, 0), covered, [1.0, np.nan, 4.0]).cells.size


def _lattice_of_balls(eps, radius):
    """The permittivity of a simple cubic lattice of balls at unit distance, for a static field: the series of
    Rayleigh as McPhedran and McKenzie extended it (Proc. R. Soc. Lond. A 359, 45, 1978)."""
    f = 4 / 3 * np.pi * radius ** 3
    a, b, c = (eps - 1) / (eps + 2), (eps - 1) / (eps + 4 / 3), (eps - 1) / (eps + 6 / 5)
    return 1 - 3 * f / (-1 / a + f + 1.304 * b * f ** (10 / 3) * (1 + 0.01479 * c * f ** (11 / 3))
                        / (1 - 0.4054 * b * f ** (7 / 3)) + 0.1259 * c * f ** (14 / 3))


@pytest.mark.parametrize("eps", [2.25, 12.0])
def test_static_field_in_a_lattice_of_balls(eps):
    """Three cells to the radius, and six: the field D of least energy with a given mean. The error of what
    the balls add is a fraction of that of the diagonal alone, and falls with the square of the cell."""
    off = []
    for n in (10, 20):
        edges = [np.linspace(0, 1, n + 1)] * 3
        balls = [Layer(Sphere((0.5, 0.5, 0.5), 0.3), 1)]
        k = _update(edges, balls, [1.0, eps])[0].real
        plain = sp.diags(np.concatenate([1 / np.real(mix(Lattice(edges, c, (True,) * 3), balls).epsilon(
            [1.0, eps])).ravel() for c in range(3)]))
        size, one = n ** 3, sp.identity(n ** 3)
        at = np.stack(np.unravel_index(np.arange(size), (n,) * 3), axis=1)
        d = [sp.csr_matrix((np.ones(size), (np.arange(size), np.ravel_multi_index(
            ((at + np.eye(3, dtype=int)[a]) % n).T, (n,) * 3))), (size, size)) - one for a in range(3)]
        curl = sp.bmat([[None, -d[2], d[1]], [d[2], None, -d[0]], [-d[1], d[0], None]]).tocsr().T
        mean = np.repeat([1.0, 0.0, 0.0], size)
        for matrix in (k, plain):
            x, _ = sla.cg(curl.T @ matrix @ curl, -curl.T @ (matrix @ mean), rtol=1e-9, maxiter=4000)
            field = mean + curl @ x
            off.append((size / (field @ (matrix @ field)) - 1) / (_lattice_of_balls(eps, 0.3) - 1) - 1)
    coarse, plain_coarse, fine, plain_fine = np.abs(off)
    assert coarse < 0.04 and coarse < plain_coarse / 3
    assert fine < coarse / 3.5 and fine < plain_fine / 8


def _scene(kinds, steps, rng=None, shape=(16, 15, 14), eps=9.0):
    """A scene of test_cpu_solver with a ball in it, and its matrix K."""
    sc = _box(shape, kinds=kinds, steps=steps, rng=rng, monitors=False)
    axes, unit = sc.grid.axes, sc.grid.axes[0].edges[-1]
    layers = [Layer(Sphere((0.52 * unit, 0.47 * unit, 0.49 * unit), 0.27 * unit), 1)]
    plain, (comp, cell, own, near) = _entries(layers, [1.0, eps], axes, sc.bloch_k)
    full = np.tile(np.eye(3), (comp.size, 1, 1))
    full[np.arange(comp.size), comp, comp] = 1 / own
    table = TensorEps(comp=comp, cell=cell, eps=full, sigma=np.zeros_like(full), near=near)
    table.validate(shape, [a.index_tables() for a in axes])
    e = [(1 / p).reshape(shape) for p in plain]
    return (dataclasses.replace(sc, eps_ex=e[0], eps_ey=e[1], eps_ez=e[2], tensor=table),
            _update(None, layers, [1.0, eps], axes)[0].real)


@pytest.mark.parametrize("wall", ["PECBoundary", "PMCBoundary"])
def test_a_closed_box_keeps_its_energy(wall):
    """Uneven cells and conducting walls: with E = K D, the sum of D E over the volumes and the product of
    the two half steps of H around it stay where they are, for thousands of steps."""
    sc, k = _scene((wall, "PECBoundary", "Periodic"), 4200, np.random.default_rng(1))
    along, across = [a.dl for a in sc.grid.axes], [a.dl_inside for a in sc.grid.axes]
    of_e, of_h = ([np.einsum("i,j,k->ijk", *((one if d == c else other)[d] for d in range(3)))
                   for c in range(3)] for one, other in ((along, across), (across, along)))
    volumes = np.concatenate([v.ravel() for v in of_e])
    solve = sla.splu(k.tocsc()).solve

    def energy(steps):
        a, b = (cpu_solver.run(sc, num_steps=n, use_shutoff=False, verbose=False, return_fields=True).fields
                for n in (steps, steps + 1))
        e = np.concatenate([a[name].ravel().astype(float) for name in ("Ex", "Ey", "Ez")])
        h = sum(float(np.sum(v * a[name].astype(float) * b[name].astype(float)))
                for v, name in zip(of_h, ("Hx", "Hy", "Hz")))
        return cpml.EPSILON_0 * float(np.sum(volumes * e * solve(e))) + cpml.MU_0 * h

    first, *later = [energy(n) for n in (500, 1500, 4000)]
    assert first > 0
    np.testing.assert_allclose(later, first, rtol=3e-4)


def test_complex_fields_step_as_real_ones():
    sc, _ = _scene(("PML", "PECBoundary", "Periodic"), 300)
    real, both = (cpu_solver.run(sc, num_steps=300, use_shutoff=False, verbose=False, return_fields=True,
                                 force_complex=c).fields for c in (False, True))
    for name in real:
        np.testing.assert_allclose(both[name].real, real[name], atol=2e-5 * np.abs(real[name]).max())


@pytest.mark.parametrize("kinds, bloch", [
    (("PML", "PECBoundary", "Periodic"), 0.0), (("PMCBoundary", "PML", "Periodic"), 0.0),
    (("PML", "PML", "BlochBoundary"), 0.3)])
def test_same_scene_same_answer_as_the_gpu_solver(kinds, bloch):
    pytest.importorskip("cupy")
    from openem import solver
    from openem.device import Kernels
    sc, _ = _scene(kinds, 400, np.random.default_rng(3))
    sc = dataclasses.replace(sc, bloch_k=(0.0, 0.0, bloch))
    options = dict(num_steps=400, use_shutoff=False, verbose=False, return_fields=True)
    gpu, cpu = solver.run(sc, kernels=Kernels(), **options).fields, cpu_solver.run(sc, **options).fields
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        a, b = np.asarray(gpu[name]), np.asarray(cpu[name])
        assert np.linalg.norm(a) > 0
        assert np.linalg.norm(a - b) < 1e-4 * np.linalg.norm(a), name


def test_the_table_survives_the_file(tmp_path):
    sc, _ = _scene(("PML", "PML", "PML"), 10)
    serialize.save(sc, tmp_path / "scene.npz")
    again = serialize.load(tmp_path / "scene.npz")
    np.testing.assert_array_equal(again.tensor.near, sc.tensor.near)
