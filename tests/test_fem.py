# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""openem.fem against exact solutions, and how fast the errors fall with the size of the elements."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fem_exact import ball, box, full_box, missed, skin, sphere
from scipy.optimize import brentq

from openem.cpml import ETA_0
from openem.em.constants import C_0
from openem.fem import assembly
from openem.fem.assembly import Layers
from openem.fem.cost import cost
from openem.fem.element import EDGES, FACE_EDGES, FACES, Kind, element, rule, shape
from openem.fem.fields import Points
from openem.fem.linear import Pattern, corrected
from openem.fem.problem import PlaneWave, Problem, Surface
from openem.fem.space import Space, arranged, with_middles

VACUUM = (lambda f: 1.0, lambda f: 1.0)
RNG = np.random.default_rng(0)
START = RNG.bit_generator.state


@pytest.fixture(autouse=True)
def _the_same_points():
    """Every test draws the same numbers, whichever run before it."""
    RNG.bit_generator.state = START


@pytest.fixture(scope="session")
def has_gpu():
    try:
        import cupy as cp
        from openem.fem import cudss
        cp.cuda.runtime.getDeviceCount()
        cudss.library()                # one that OPENEM_CUDSS names and that fails is an error, not this
    except ImportError:
        return False
    except cp.cuda.runtime.CUDARuntimeError:
        return False
    return True


@pytest.fixture
def gpu(has_gpu):
    """Everything is solved the way it is solved on this machine: :func:`test_gpu_and_numpy_agree` is for
    both."""
    return has_gpu


def _freq(k):
    """The frequency with the wave number k per unit of the mesh (1 um)."""
    return k * C_0 / (2 * np.pi)


def _error(found, exact):
    return np.linalg.norm(found - exact) / np.linalg.norm(exact)


def _falls(errors, sizes):
    return np.log(errors[0] / errors[1]) / np.log(sizes[1] / sizes[0])


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_rule_integrates_polynomials(dimension):
    at, weights = rule(dimension, 4)
    for powers in ([7, 0, 0], [2, 3, 2], [1, 1, 5]):
        powers = powers[:dimension]
        # the integral of x^a y^b z^c over the unit simplex is a! b! c! / (a + b + c + d)!
        exact = np.prod([float(np.prod(np.arange(1, p + 1))) for p in powers])
        exact /= float(np.prod(np.arange(1, sum(powers) + dimension + 1)))
        assert np.sum(weights * np.prod(at ** powers, axis=1)) == pytest.approx(exact, rel=1e-13)


@pytest.mark.parametrize("order, on_triangle, in_all", [(1, 3, 6), (2, 8, 20), (3, 15, 45)])
def test_functions_of_a_face_are_those_of_a_triangle(order, on_triangle, in_all):
    """Along a face the functions of its edges and its own are those of a triangle and all others vanish, so
    that the field along a face is the same in both elements beside it."""
    flat, solid = element(2, order), element(3, order)
    assert (flat.count, solid.count) == (on_triangle, in_all)
    corners = np.vstack([np.zeros(3), np.eye(3)])
    at = RNG.dirichlet(np.ones(3), 7)
    plane = flat.values(at[:, 1:])
    for face, (nodes, edges) in enumerate(zip(FACES, FACE_EDGES)):
        x = corners[nodes]
        along = solid.values(at @ x) @ (x[1:] - x[0]).T
        mine = np.concatenate([np.ravel(edges[:, None] * solid.on_edge + np.arange(solid.on_edge)),
                               6 * solid.on_edge + face * solid.on_face + np.arange(solid.on_face)])
        assert np.abs(along[mine] - plane).max() < 1e-12
        assert np.abs(np.delete(along, mine, axis=0)).max() < 1e-12
    assert len(EDGES) == 6


def test_a_pattern_holds_the_upper_half():
    groups = [np.array([[0, 2, -1], [3, 1, 2]]), np.array([[3, 0]])]
    pattern, full = Pattern(groups, 4), np.zeros((4, 4))
    values = np.zeros(len(pattern.columns) + 1, dtype=complex)
    for rows in groups:
        small = RNG.normal(size=(len(rows), rows.shape[1], rows.shape[1]))
        small = small + small.transpose(0, 2, 1)
        for r, s in zip(rows, small):
            full[np.ix_(r[r >= 0], r[r >= 0])] += s[np.ix_(r >= 0, r >= 0)]
        i, j = np.triu_indices(rows.shape[1])
        pattern.add(values, rows[:, i], rows[:, j], small[:, i, j])
    x = RNG.normal(size=(4, 2))
    assert np.allclose(pattern.product(values[:-1])(x), full @ x, atol=1e-14)


@pytest.mark.parametrize("bend, layers", [(0.0, None), (0.08, None), (0.0, 0.4)],
                         ids=["straight", "curved", "matched"])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_gpu_and_numpy_agree(has_gpu, order, bend, layers):
    """The same matrix, to the last digits, and the same solution, with media that are full matrices."""
    if not has_gpu:
        pytest.skip("there is no GPU, or no cuDSS")
    nodes, cells, walls = full_box(3, bend=bend)
    bodies, small = np.arange(len(cells)) % 2, RNG.normal(size=(3, 3, 3))
    small = small + small.transpose(0, 2, 1)
    eps = np.diag([2, 3 + 0.1j, 2.5]) + 0.1 * (small[0] + 0.2j * small[1])
    mu = np.diag([1.2, 1, 1.1]) + 0.05 * small[2]
    around = layers and Layers(np.full(3, 0.3), np.full(3, 0.6), layers, 3.0)
    here, there = (Problem(nodes, cells, bodies, [(lambda f: eps, lambda f: mu), VACUUM], order=order,
                           conductors=walls[:20], matched=(0, 1) if layers else (), layers=around,
                           middle=_freq(3.0), gpu=on) for on in (False, True))
    a, b = here.matrix(_freq(3.0)), there.matrix(_freq(3.0)).get()
    assert np.array_equal(here.pattern.columns, there.pattern.columns.get())
    assert np.abs(a - b).max() < 1e-13 * np.abs(a).max()
    sides = RNG.normal(size=(here.space.count, 2)) + 1j * RNG.normal(size=(here.space.count, 2))
    x, y = (p.solve(_freq(3.0), sides) for p in (here, there))
    assert np.abs(x - y).max() < 1e-7 * np.abs(x).max()


@pytest.mark.parametrize("bend", [0.0, 0.08], ids=["straight", "curved"])
@pytest.mark.parametrize("order, sizes", [(1, (3, 6)), (2, (2, 4)), (3, (2, 3))])
def test_a_given_wave(gpu, order, sizes, bend):
    """A plane wave in a medium with loss and permeability, given on the walls of a box: the field and
    its curl converge with the order of the elements."""
    k, eps, mu = 3.0, (2 + 0.3j) / 1.25, 1.25
    wave = PlaneWave(np.array([1, 2, 2]) / 3, np.array([2, -2, 1]) / 3 + 0.1j * np.array([2, 1, -2]),
                     index=np.sqrt(eps * mu))
    at, errors = RNG.uniform(0.02, 0.98, (1000, 3)), []
    for n in sizes:
        nodes, cells, walls = full_box(n, bend=bend)
        p = Problem(nodes, cells, np.zeros(len(cells), int), [(lambda f: eps, lambda f: mu)], order=order,
                    conductors=walls, gpu=gpu)
        given = np.zeros((p.space.count, 1), dtype=complex)
        given[p.on_walls, 0] = p.space.interpolate(wave.electric(k), p.walls)
        electric, curl = Points(p.space, at).fields(p.solve(_freq(k), 0 * given, given))
        errors.append([_error(electric[0], wave.electric(k)(at)), _error(curl[0], wave.curl(k)(at))])
    assert np.all(_falls(np.array(errors), sizes) > order - 0.3)
    assert errors[1][0] < missed(order, 2 * np.pi * sizes[1] / k / abs(wave.index))[1]


@pytest.mark.parametrize("order, sizes", [(1, (4, 8)), (2, (2, 4))])
@pytest.mark.parametrize("potentials", [False, True], ids=["edges", "potentials"])
def test_a_wave_between_sides_with_a_phase(gpu, potentials, order, sizes):
    """The wave of :func:`test_a_given_wave`, given at two sides of a box only: the other two pairs of sides
    have the same unknowns, with the factor that it gains from one to the other."""
    k, index = 3.0, 2 ** 0.5
    wave = PlaneWave(np.array([1, 2, 2]) / 3, np.array([2, -2, 1]) / 3, index=index)
    at, errors = RNG.uniform(0.0, 1.0, (1000, 3)), []
    for n in sizes:
        nodes, cells, walls = full_box(n)
        step = np.rint(nodes * 2 * n).astype(int)
        beyond = step[:, :2] == 2 * n
        places = {tuple(s): i for i, s in enumerate(step)}
        same = np.array([places[tuple(s)] for s in step - np.pad(beyond, ((0, 0), (0, 1))) * 2 * n])
        ends = np.all(nodes[walls, 2] == nodes[walls[:, :1], 2], axis=1)
        p = Problem(nodes, cells, np.zeros(len(cells), int), [(lambda f: index ** 2, lambda f: 1.0)],
                    order=order, conductors=walls[ends], same=same, shifted=beyond @ [1, 2], gpu=gpu,
                    turns=lambda f: np.exp(1j * k * index * np.array([1, 2, 0]) / 3), potentials=potentials)
        given, turns = np.zeros((p.space.count, 1), dtype=complex), p.turns(_freq(k))
        given[p.on_walls, 0] = p.space.interpolate(wave.electric(k), p.walls, turns)
        electric, curl = Points(p.space, at).fields(p.solve(_freq(k), 0 * given, given), turns)
        errors.append([_error(electric[0], wave.electric(k)(at)), _error(curl[0], wave.curl(k)(at))])
    assert np.all(_falls(np.array(errors), sizes) > order - 0.3)
    assert errors[1][0] < missed(order, 2 * np.pi * sizes[1] / k / index)[1]


@pytest.mark.parametrize("order", [1, 2, 3])
def test_potentials_hold_at_any_frequency(gpu, order):
    """They span the same fields as the edge functions, and keep them where these lose their digits."""
    wave = PlaneWave(np.array([1, 2, 2]) / 3, np.array([2, -2, 1]) / 3, index=np.sqrt(2.0))
    nodes, cells, walls = full_box(3, bend=0.0)
    at = RNG.uniform(0.02, 0.98, (200, 3))

    def solve(k, potentials):
        p = Problem(nodes, cells, np.zeros(len(cells), int), [(lambda f: 2.0, lambda f: 1.0)], order=order,
                    conductors=walls, gpu=gpu, potentials=potentials)
        given = np.zeros((p.space.count, 1), dtype=complex)
        given[p.on_walls, 0] = p.space.interpolate(wave.electric(k), p.walls)
        fields = Points(p.space, at).fields(p.solve(_freq(k), 0 * given, given))
        return p, [f[0] for f in fields]
    (plain, before), (split, after) = solve(3.0, False), solve(3.0, True)
    assert plain.size == split.size
    assert all(_error(a, b) < 1e-8 for a, b in zip(after, before))
    for k in (1e-4, 1e-7):
        split, (electric, curl) = solve(k, True)
        assert _error(electric, wave.electric(k)(at)) < 10 * k + 1e-8
        assert _error(curl, wave.curl(k)(at)) < 10 * k + 1e-5
        assert split.solver.single == gpu
    with pytest.raises(ValueError, match="potentials=True"):
        solve(1e-5, False)


def test_factors_change_to_double_precision(gpu):
    """Where single precision does not do: an inner layer of elements 100,000 times thinner."""
    nodes, cells, walls = full_box(3)
    nodes[:, 0] = np.interp(nodes[:, 0], [0, 1 / 3, 2 / 3, 1], [0, 0.5, 0.5 + 3e-6, 1])
    wave = PlaneWave(np.array([1, 2, 2]) / 3, np.array([2, -2, 1]) / 3)
    p = Problem(nodes, cells, np.zeros(len(cells), int), [VACUUM], conductors=walls, gpu=gpu)
    given = np.zeros((p.space.count, 1), dtype=complex)
    given[p.on_walls, 0] = p.space.interpolate(wave.electric(1.0), p.walls)
    at = RNG.uniform(0.02, 0.98, (200, 3))
    found = Points(p.space, at).fields(p.solve(_freq(1.0), 0 * given, given))[0][0]
    assert not p.solver.single and p.solver.residual < 1e-10
    assert _error(found, wave.electric(1.0)(at)) < 1e-2


@pytest.mark.parametrize("order, sizes", [(1, (3, 6)), (2, (3, 5)), (3, (2, 3))])
def test_resonances_of_a_box(gpu, order, sizes):
    """The wave numbers converge with twice the order of the elements, and no other modes appear."""
    size = np.array([1.0, 0.8, 0.6])
    counts = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    counts = counts[(counts > 0).sum(axis=1) >= 2]
    exact = np.pi * np.linalg.norm(counts / size, axis=1)
    exact = np.sort(np.repeat(exact, 1 + np.all(counts > 0, axis=1)))[:4]
    errors = []
    for n in sizes:
        nodes, cells, walls = full_box(n, size)
        p = Problem(nodes, cells, np.zeros(len(cells), int), [VACUUM], order=order, conductors=walls,
                    gpu=gpu)
        freqs, *_ = p.resonances(_freq(0.95 * exact[0]), 4)
        errors.append(np.abs(np.sort(freqs.real) / _freq(exact) - 1))
    assert errors[1].max() < missed(order, 2 * np.pi * sizes[1] / exact[-1])[0]
    assert np.mean(_falls(np.array(errors), sizes)) > 2 * order - 0.7


def test_the_nearest_resonances(gpu):
    """Those nearest by the square of the frequency, on both sides of it, and where there are fewer than were
    asked for between it and zero."""
    size = np.array([1.0, 0.8, 0.6])
    counts = np.stack(np.meshgrid(*[np.arange(6)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    counts = counts[(counts > 0).sum(axis=1) >= 2]
    exact = np.repeat(np.pi * np.linalg.norm(counts / size, axis=1), 1 + np.all(counts > 0, axis=1))
    nodes, cells, walls = full_box(4, size)
    p = Problem(nodes, cells, np.zeros(len(cells), int), [VACUUM], order=2, conductors=walls, gpu=gpu)
    for k, count in ((2.0, 3), (6.0, 7), (8.0, 9)):
        nearest = np.sort(exact[np.argsort(np.abs(exact ** 2 - k ** 2))][:count])
        assert np.sort(p.resonances(_freq(k), count)[0].real) == pytest.approx(_freq(nearest), rel=4e-3)


def test_resonances_of_a_ball(gpu):
    """Curved elements: the lowest modes of a sphere, TM101 and TM102 with their three and five directions.
    The errors fall at least with the third power of the size."""
    exact = np.array([2.74370726901] * 3 + [3.87023858022] * 5)
    errors = []
    for n in (2, 4):
        nodes, cells, walls, *_ = ball(n)
        p = Problem(nodes, cells, np.zeros(len(cells), int), [VACUUM], order=2, conductors=walls, gpu=gpu)
        freqs, *_ = p.resonances(_freq(2.7), 8)
        errors.append(np.abs(np.sort(freqs.real) / _freq(exact) - 1))
    assert errors[1].max() < 1.5e-3
    assert np.mean(_falls(np.array(errors), (2, 4))) > 2.5


def test_quality_factors(gpu):
    """A box of a dielectric with loss, and one with walls of a real metal (D. M. Pozar, "Microwave
    Engineering", section 6.3): TE101, whose field has no component along the shortest side's ends."""
    a, b, d = size = np.array([1.0, 0.5, 0.8])
    nodes, cells, walls = full_box((4, 2, 4), size)
    bodies, k = np.zeros(len(cells), int), np.pi * np.hypot(1 / a, 1 / d)
    lossy = Problem(nodes, cells, bodies, [(lambda f: 2.0 * (1 + 0.01j), lambda f: 1.0)], conductors=walls,
                    gpu=gpu)
    freq = lossy.resonances(_freq(k / np.sqrt(2)))[0][0]
    assert freq / _freq(k) * np.sqrt(2 * (1 + 0.01j)) == pytest.approx(1, abs=3e-4)

    ohm, eta = 0.5, 376.730313668
    metal = Surface(walls, lambda f: ohm * (1 - 1j))
    metal = Problem(nodes, cells, bodies, [VACUUM], order=3, surfaces=[metal], gpu=gpu)
    freq = metal.resonances(_freq(k))[0][0]
    exact = (k * a * d) ** 3 * b * eta / (2 * np.pi ** 2 * ohm) / (
        2 * a ** 3 * b + 2 * b * d ** 3 + a ** 3 * d + a * d ** 3)
    assert -freq.real / (2 * freq.imag) == pytest.approx(exact, rel=2e-3)
    # the reactance of the metal, equal to its resistance, lowers the frequency by 1 / (2 Q)
    assert freq.real / _freq(k) - 1 == pytest.approx(-1 / (2 * exact), rel=0.05)


def test_the_small_equation_is_the_large_one(gpu):
    """Products of a few fields with the matrix at frequencies over a band of 1 to 10: in curved elements,
    with a tensor that changes with the frequency, in matched layers, and on a surface."""
    from openem.fem.sweep import Small
    nodes, cells, walls = full_box((3, 3, 3), np.ones(3))
    nodes = nodes + 0.05 * np.sin(np.pi * nodes) * np.sin(np.pi * nodes[:, [1, 2, 0]])
    bodies = (nodes[cells[:, :4]].mean(axis=1)[:, 0] > 0.5).astype(int) + RNG.integers(0, 2, len(cells)) * 2

    def turning(f):
        out = np.diag([2.0, 3.0, 1.5 + 1j * _freq(1) / f]) + 0j
        out[0, 1] = out[1, 0] = 0.3 / (1 - (f / _freq(3.3)) ** 2 - 0.1j)
        return out
    media = [VACUUM, (turning, lambda f: 1.3), (lambda f: 4.0, lambda f: 1 + 1j * _freq(1) / f), VACUUM]
    low, high = _freq(1), _freq(10)
    p = Problem(nodes, cells, bodies, media, conductors=walls[:20], gpu=gpu, matched=(1, 3),
                layers=Layers(np.full(3, 0.3), np.full(3, 0.6), 0.4, 3.0), middle=math.sqrt(low * high),
                surfaces=[Surface(walls[30:50], lambda f: 20 * (1 - 1j) * (f / low) ** 0.5)])
    small = Small(p, low, high, RNG.uniform(0.5, 2, p.size))
    fields = p.gather.T @ (RNG.normal(size=(p.size, 5)) + 1j * RNG.normal(size=(p.size, 5)))
    for some in (fields[:, :2], fields[:, 1:4], fields[:, 4:]):           # one of them comes twice
        small.add(some)
    assert small.fields.shape[1] == 5
    every = p.gather @ np.hstack([small.probes, small.fields]) / np.bincount(p.equations[p.free])[:, None]
    for f in np.geomspace(low, high, 4):
        product = p.pattern.product(p.matrix(f))(p.pattern.xp.asarray(every[:, 10:]))
        exact = every.T @ (product if isinstance(product, np.ndarray) else product.get())
        assert np.allclose(small.matrix(f), exact, rtol=0, atol=1e-9 * np.abs(exact).max())


def test_corrections_make_up_for_poor_factors():
    """With factors that leave three of the unknowns wrong by more than themselves a plain correction by the
    residual goes astray. The best sum of the corrections is exact after one solve for each kind of error."""
    n = 60
    wrong = np.ones(n)
    wrong[[3, 20, 41]] = [5.0, 0.2, -3.0]
    a = np.diag(np.arange(1.0, n + 1)) + 0j
    b = RNG.normal(size=(n, 2)) + 1j * RNG.normal(size=(n, 2))
    x, residual, solves = corrected(lambda r: wrong[:, None] * np.linalg.solve(a, r), lambda x: a @ x, b, np)
    assert np.allclose(x, np.linalg.solve(a, b), rtol=1e-9) and residual < 1e-10 and 4 <= solves <= 6
    with np.errstate(invalid="ignore"):
        assert not corrected(lambda r: r * np.nan, lambda x: a @ x, b, np)[1] < 1


@pytest.mark.parametrize("eps, mu", [(2.5 + 0.5j, 1.0), (1.5, 2.0), (None, 1.0)],
                         ids=["lossy", "magnetic", "conductor"])
def test_a_sphere(gpu, eps, mu):
    """What a sphere scatters, with the exact scattered field given on a larger sphere around it."""
    if not gpu and eps != 2.5 + 0.5j:
        pytest.skip("on a GPU only, to save time")
    k, freq, errors, sizes = 4.0, _freq(4.0), [], (2, 4)
    at = RNG.normal(size=(1000, 3))
    at *= (RNG.uniform(0.02, 0.98, 1000) ** (1 / 3) / np.linalg.norm(at, axis=1))[:, None]
    if eps is None:
        at = at[np.linalg.norm(at, axis=1) > 0.52]         # the mesh does not meet the sphere exactly
    wave = PlaneWave(np.array([0, 0, 1.0]), np.array([1.0, 0, 0]))
    media = [VACUUM, (lambda f: eps, lambda f: mu)]
    for n in sizes:
        nodes, cells, outer, inner, inside = ball(n, hollow=eps is None)
        p = Problem(nodes, cells, inside.astype(int), media[:1] if eps is None else media, ends=outer,
                    conductors=inner if eps is None else None, gpu=gpu)
        fields = p.scattered(freq, [wave], VACUUM, [
            lambda x: sphere(x, k, 0.5, eps, mu)[0].reshape(x.shape) - wave.electric(k)(x)])
        electric, curl = Points(p.space, at).fields(fields)
        exact = sphere(at, k, 0.5, eps, mu)
        errors.append([_error(electric[0] + wave.electric(k)(at), exact[0]),
                       _error(curl[0] + wave.curl(k)(at), exact[1])])
    # Elements of second order with edges of 1 / n miss (k / 2n)^2 / 4 of a wave at the worst point: 2.5 / n^2
    # inside the sphere, where k is 6.3. The error falls with the square of n, and a little slower at first,
    # as the elements at the surface are bent the more the larger they are.
    assert np.all(errors[1] < np.array([1.6, 2.9]) / sizes[1] ** 2)
    assert np.all(_falls(np.array(errors), sizes) > 1.5)


def _guide(steps, size, media, body=None, *, order, gpu=False, keep=None):
    """A guide along z with conducting walls: the problem and the triangles at its two ends. ``body`` says to
    which body the points of the axis belong, and ``keep`` which points of the cross-section are meshed."""
    nodes, cells = box(steps, size)
    middle = nodes[cells].mean(axis=1)
    cells, middle = (x if keep is None else x[keep(middle)] for x in (cells, middle))
    nodes, cells, walls = with_middles(nodes, cells, skin(cells))
    low, high = (np.all(np.abs(nodes[walls][:, :3, 2] - z) < 1e-9, axis=1) for z in (0, size[2]))
    ends = [walls[low], walls[high]]
    bodies = np.zeros(len(cells), int) if body is None else body(middle).astype(int)
    p = Problem(nodes, cells, bodies, media, order=order, conductors=walls[~low & ~high], gpu=gpu,
                surfaces=[Surface(t, lambda f: ETA_0) for t in ends])
    return p, [p.section(t, 2) for t in ends]


@pytest.mark.parametrize("order, sizes", [(1, (4, 8)), (2, (2, 4)), (3, (2, 4))])
def test_modes_of_a_guide(order, sizes):
    """Two modes of a hollow guide, and the first of one that is half filled. The elements change how fast the
    field varies across the guide, kx, a little, and what is left along it, b, by (kx / b)^2 times as much."""
    k, a, b = 4.0, 2.0, 0.9
    exact = np.sqrt([k * k - (np.pi / a) ** 2, k * k - (2 * np.pi / a) ** 2])

    def sides_meet(beta):
        inner, outer = np.sqrt(4 * k * k - beta ** 2 + 0j), np.sqrt(k * k - beta ** 2 + 0j)
        return (np.tan(inner * a / 2) / inner + np.tan(outer * a / 2) / outer).real
    half = brentq(sides_meet, 7.4, 7.6)
    errors = []
    for n in sizes:
        size, media = (a, b, 0.3), [VACUUM, (lambda f: 4.0, lambda f: 1.0)]
        p, (end, _) = _guide((2 * n, n, 1), size, media, order=order)
        found = p.guided(_freq(k), end, 1)
        filled, (end, _) = _guide((2 * n, n, 1), size, media, lambda x: x[:, 0] < a / 2, order=order)
        slow = filled.guided(_freq(k), end, 0).b[0]
        errors.append([*np.abs(found.b[:2] / exact - 1), abs(slow / half - 1)])
        count = len(found.b)
        assert np.allclose(found.fields.T @ found.currents, 2 * np.eye(count), atol=1e-8)
        assert found.fades()[-1] and not found.fades()[:2].any()
    across = np.sqrt(np.append(k * k - exact ** 2, half ** 2 - k * k))         # the last one without filling
    for kx, b, error in zip(across, [*exact, half], errors[1]):
        # the edges of a plane are more often along x than those of a volume: 2.2 times as much at most
        assert error < 2.2 * missed(order, 2 * np.pi * sizes[1] / kx)[0] * (kx / b) ** 2
    assert np.all(_falls(np.array(errors), sizes) > 2 * order - 1)


def test_the_wave_of_a_line_of_two_conductors():
    """It goes with the speed of light in the medium, on any mesh, and points inward at the low side."""
    p, (end, _) = _guide((6, 6, 1), (1.0, 1.0, 0.2), [(lambda f: 2.1, lambda f: 1.3)], order=2,
                         keep=lambda x: np.abs(x[:, :2] - 0.5).max(axis=1) > 1 / 6)
    found = p.guided(_freq(4.0), end, 0)
    assert found.b[0] == pytest.approx(4 * np.sqrt(2.1 * 1.3), rel=1e-9)
    slow = p.guided(_freq(4e-6), end, 0)
    assert slow.b[0] == pytest.approx(4e-6 * np.sqrt(2.1 * 1.3), rel=1e-9)
    assert slow.line[0] == pytest.approx(found.line[0], rel=1e-9)
    whole = np.zeros((p.space.count, 1), dtype=complex)
    whole[found.at] = found.fields[:, :1]
    left = Points(p.space, np.array([[0.25, 0.45, 0.001]])).fields(whole)[0][0, 0]
    assert left[0].real > 10 * abs(left[1]) and abs(left[0].imag) < 1e-6 * left[0].real


@pytest.mark.parametrize("order, n", [(1, 6), (2, 3), (3, 2)])
def test_a_slab_in_a_guide(gpu, order, n):
    """Reflection and transmission of a lossy slab between two cross-sections that take up what arrives. They
    are off by the error of the phase that the wave gains in the slab."""
    k, size, eps = 2.5, (2.0, 0.9, 2.4), 4 + 0.2j
    p, ends = _guide((2 * n, n, 3 * n), size, [VACUUM, (lambda f: eps, lambda f: 1.0)],
                     lambda x: np.abs(x[:, 2] - 1.2) < 0.4, order=order, gpu=gpu)
    freq = _freq(k)
    modes, waves = [p.guided(freq, s, 0) for s in ends], np.eye(2)[:, None]
    _, leaving = p.fed(freq, modes, [np.pad(w, ((0, len(m.b) - 1), (0, 0))) for m, w in zip(modes, waves)])
    leaving = np.array([m[0] for m in leaving])
    outside, within = (np.sqrt(e * k * k - (np.pi / size[0]) ** 2 + 0j) for e in (1.0, eps))
    r, once = (outside - within) / (outside + within), np.exp(1j * within * 0.8)
    way = np.exp(2j * outside * 0.8) / (1 - r * r * once ** 2)
    back, through = r * (1 - once ** 2) * way, (1 - r * r) * once * way
    late = missed(order, 2 * np.pi * n / abs(k * np.sqrt(eps)))[0] * abs(k * k * eps / within) * 0.8
    assert np.abs(leaving - [[back, through], [through, back]]).max() < late


def test_points_are_found_in_curved_elements():
    nodes, cells, _ = full_box(3, bend=0.08)
    p = Problem(nodes, cells, np.zeros(len(cells), int), [VACUUM], order=1, gpu=False)
    found = Points(p.space, np.vstack([RNG.uniform(0.01, 0.99, (500, 3)), [[1.5, 0.5, 0.5]]]))
    assert np.all(found.cell[:-1] >= 0) and found.cell[-1] < 0
    assert assembly.pairs(Kind(1)).shape == (2, 21) and len(skin(cells[:, :4])) == 108


def test_a_point_is_where_its_place_says():
    """An element over a wide part of a sphere, where Newton's method does not always arrive."""
    low, side = np.cos(0.9), np.sin(0.9)
    corners = np.array([[side, 0, low], [-side / 2, np.sqrt(0.75) * side, low],
                        [-side / 2, -np.sqrt(0.75) * side, low], [0, 0, 2.2]])
    nodes, cells = with_middles(corners, np.array([[0, 1, 2, 3]]))
    on_sphere = np.nonzero(np.abs(nodes[:, 2] - low) < 1e-9)[0]
    nodes[on_sphere] /= np.linalg.norm(nodes[on_sphere], axis=1, keepdims=True)
    at = RNG.uniform(-1, 2.2, (100_000, 3))
    found = Points(Space(nodes, arranged(cells), 1), at)
    use = found.cell >= 0
    there = shape(found.place[use])[0] @ nodes[found.space.cells[0]]
    assert use.sum() > 1000 and np.abs(there - at[use]).max() < 1e-5


@pytest.mark.parametrize("unknowns, solutions, gpu, memory, seconds", [
    (339380, 3, True, 2.63e9, 3.8), (475354, 3, True, 4.82e9, 5.9), (708981, 3, True, 9.75e9, 5.6),
    (2776248, 3, True, 37.0e9, 26.3), (25326, 1, False, 1.1e9, 4.3), (61416, 1, False, 2.8e9, 28.2)])
def test_what_a_run_takes(unknowns, solutions, gpu, memory, seconds):
    """Runs that were measured, against the factor of two that the estimate claims."""
    expected = cost(unknowns // 6, unknowns, solutions, gpu)
    assert memory / 2 < expected.memory < 2 * memory and seconds / 2 < expected.seconds < 2 * seconds


@pytest.mark.parametrize("unknowns, solutions, seconds", [
    (833226, 13, 43.6), (1744772, 15, 110.2), (2256446, 19, 173.3)])
def test_what_a_band_takes(unknowns, solutions, seconds):
    """A band from a few solutions (``sweep``), which adds the work on the small equation."""
    plain, band = (cost(unknowns // 6, unknowns, solutions, band=on) for on in (False, True))
    assert plain.seconds < band.seconds and seconds / 1.5 < band.seconds < 1.5 * seconds
    assert plain.memory < band.memory < 1.5 * plain.memory
