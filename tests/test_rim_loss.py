# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The loss at the rim of a sheet that stands for a foil of a given thickness (openem.scene.rim).

1. The field at a rim on the grid, how the missing loss is shared out, and an isolated strip
   against the closed form of a thin foil.
2. The table: which edges are on a rim, and what they and the H beyond them take.
3. The physics: a wave along a strip between walls decays as its static field says; the two
   solvers agree; the table survives the scene file.
4. From a simulation and from a description: the thickness of a lossy metal.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from openem import cpml, cpu_solver, serialize
from openem import flux as flux_mod
from openem.grid import Axis, Grid
from openem.model import FluxMonitor, PointDipole, Scene
from openem.waveform import Waveform

C0 = cpml.C_0
ETA0 = cpml.MU_0 * C0
KEYS = ("ex", "ey", "ez")
ONE = (1.0, 1.0, 1.0, 1.0)              # equal cells around a rim


# ------------------------------------------------------------ building blocks

def _grid(edges, kinds=("PML", "PML", "PML")) -> Grid:
    return Grid(*(Axis(np.asarray(e, dtype=np.float64), k, k) for e, k in zip(edges, kinds)))


def _uneven(n: int, seed: int, dl: float = 1e-3) -> np.ndarray:
    d = np.random.default_rng(seed).uniform(0.7, 1.4, n) * dl
    return np.concatenate([[0.0], np.cumsum(d)])


def _flat(shape, cells) -> np.ndarray:
    return np.array([np.ravel_multi_index(c, shape) for c in cells], dtype=np.int64)


def _sheet(shape, k, i_cells, j_cells) -> dict:
    """The conducting cells of a sheet on the grid line ``k`` along z that covers the cells
    ``i_cells`` along x and ``j_cells`` along y."""
    ex = [(i, j, k) for i in i_cells for j in (*j_cells, j_cells[-1] + 1)]
    ey = [(i, j, k) for i in (*i_cells, i_cells[-1] + 1) for j in j_cells]
    return {"ex": _flat(shape, ex), "ey": _flat(shape, ey), "ez": np.zeros(0, dtype=np.int64)}


def _all(pec: dict, value: float) -> dict:
    return {key: np.full(pec[key].size, value) for key in pec}


def _lattice(shape, held: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Laplace's equation on a square lattice with the values of the nodes ``held`` given: every
    other node is the mean of its four neighbours."""
    node = np.arange(held.size).reshape(shape)
    one = np.concatenate([node[:-1].ravel(), node[:, :-1].ravel()])
    other = np.concatenate([node[1:].ravel(), node[:, 1:].ravel()])
    w = np.ones(one.size)
    m = sparse.coo_matrix((np.concatenate([w, w, -w, -w]),
                           (np.concatenate([one, other, one, other]),
                            np.concatenate([one, other, other, one]))),
                          shape=(held.size, held.size)).tocsr()
    free = ~held.ravel()
    out = np.array(value, dtype=np.float64).ravel()
    out[free] = spsolve(m[free][:, free].tocsc(), -(m[free][:, ~free] @ out[~free]))
    return out.reshape(shape)


def _wave(num_steps: int, dt: float, f0: float, fwidth: float) -> Waveform:
    """A Gaussian pulse without a mean, sampled at whole and half steps."""
    n = np.arange(num_steps + 1, dtype=np.float64)
    sig = 1.0 / (2.0 * np.pi * fwidth)
    t0 = 5.0 * sig

    def g(t):
        return np.exp(-0.5 * ((t - t0) / sig) ** 2) * np.sin(2 * np.pi * f0 * (t - t0))

    a_int, a_half = g(n * dt), g((n + 0.5) * dt)
    return Waveform(amp_int=a_int, amp_half=a_half, amp_int_complex=a_int.astype(np.complex128),
                    dt=dt, amp_half_complex=a_half.astype(np.complex128))


# ------------------------------------------------------------ 1. the field at a rim

def test_the_field_at_a_rim_on_a_square_lattice():
    from openem.scene import rim
    assert rim.STOP == pytest.approx(290.8, rel=1e-4)
    field = rim.rim_field(ONE, ONE, ONE, ONE)
    assert field.reach == pytest.approx(0.354, abs=2e-3)       # the sheet ends a third of a cell on
    assert field.stop == pytest.approx(0.0744, rel=3e-3)       # the faces lose as a foil 21.6 cells
    assert field.stop * rim.STOP == pytest.approx(21.6, rel=3e-3)                       # thick
    # the H beyond the rim is sqrt(2) times each of the two H above and below the rim, so the
    # current of the edge is 1 + sqrt(2) times it; the next field has the sign of the first
    # beyond the rim and the other sign in the current
    assert field.beyond[0] == pytest.approx(0.6506, rel=2e-3)
    assert field.current[0] == pytest.approx((1 + math.sqrt(2)) * math.sqrt(field.beyond[0]),
                                             rel=1e-3)
    assert field.beyond[1] > 0 > field.current[1] and field.short < 0

    for foil in (1e-4, 1e-2, 1.0, 10.0):
        more, edge = rim.rim_weights(field, foil)
        log = math.log(rim.STOP * field.stop / foil)
        assert more > -1 and edge > 0
        # what the two take together: the loss the faces are short of in A^2 and in A B
        assert more * field.beyond[0] + edge * field.current[0] ** 2 == pytest.approx(0.5 * log)
        assert (2 * more * field.beyond[1] + 2 * edge * field.current[0] * field.current[1]
                == pytest.approx(field.short))
    assert rim.rim_weights(field, 25.0) == (0.0, 0.0)          # the faces alone lose enough

    # cells that are not equal: flatter cells beyond the rim, others inside and to the sides
    other = rim.rim_field((1.3, 1.0, 0.9, 1.1), (1.0, 1.5, 2.0, 2.5), (0.7,) * 4,
                          (0.5, 0.7, 1.0, 1.4))
    assert other.stop == pytest.approx(0.0592, rel=5e-3) and 0.2 < other.reach < 0.5
    mirrored = rim.rim_field((1.3, 1.0, 0.9, 1.1), (1.0, 1.5, 2.0, 2.5), (0.5, 0.7, 1.0, 1.4),
                             (0.7,) * 4)
    assert mirrored.stop == pytest.approx(other.stop, rel=1e-9)
    assert mirrored.current == pytest.approx(other.current, rel=1e-9)


@pytest.mark.parametrize("cells", [6, 12])
def test_a_strip_loses_what_the_closed_form_of_a_thin_foil_says(cells):
    """A strip of the width ``2 a`` alone in space has the potential ``Re arccosh((x + i z) / a)``
    and the current ``1 / sqrt(a^2 - x^2)`` on each face. Cut off at the distance ``s`` from the
    rims, its two faces lose ``(2 / a) ln((2 a - s) / s)`` times Rs: with ``s = t / 290.8`` that
    is the resistance ``Rs ln(290.8 w / t) / (pi^2 w)`` of a foil of the width w, per length and
    for the whole current. The strip here is ``cells`` wide on a square lattice."""
    from openem.scene import rim
    field = rim.rim_field(ONE, ONE, ONE, ONE)
    half, far = cells // 2, 80
    a = half + field.reach                          # where the strip acts as if it ended
    c = far                                         # the node at the centre
    x = np.arange(-far, far + 1, dtype=np.float64)
    value = np.arccosh((x[:, None] + 1j * x[None, :]) / a).real
    held = np.zeros((x.size, x.size), dtype=bool)
    held[[0, -1], :] = held[:, [0, -1]] = True
    held[c - half:c + half + 1, c] = True
    value[c - half:c + half + 1, c] = 0.0
    psi = _lattice(held.shape, held, value)
    on = np.arange(c - half, c + half + 1)
    faces = float((psi[on, c + 1] ** 2 + psi[on, c - 1] ** 2).sum())
    beyond = float(psi[c + half + 1, c] ** 2 + psi[c - half - 1, c] ** 2)
    current = [psi[i, c + 1] + psi[i, c - 1] + psi[i + s, c]
               for i, s in ((c + half, 1), (c - half, -1))]

    def closed(stop: float) -> float:
        return 2.0 / a * math.log((2 * a - stop) / stop)

    # the faces alone: the integral cut off at the stop of the grid, less what they are short
    # of in the next term of the field
    assert faces + beyond == pytest.approx(closed(field.stop), rel=0.02)
    assert faces + beyond < closed(field.stop) * (1 - 0.003)
    for foil in (1e-3, 1e-2, 1e-1, 1.0):            # in cells
        more, edge = rim.rim_weights(field, foil)
        total = faces + (1 + more) * beyond + edge * sum(v ** 2 for v in current)
        assert total == pytest.approx(closed(foil / rim.STOP), rel=2e-3)
        # the H beyond the rim alone would be too low by a few per cent
        log = math.log(rim.STOP * field.stop / foil)
        alone = faces + (1 + 0.5 * log / field.beyond[0]) * beyond
        assert alone < closed(foil / rim.STOP) * (1 - 0.06 / cells)


# ------------------------------------------------------------ 2. the table

def _rim_by_hand(grid: Grid, line: int, level: int, across: int, normal: int, out: int,
                 foil: float, rs: float):
    """What a rim adds, from the cells around it: the magnetic conductivity of the H beyond it
    and the ratio of E to the curl of H on its edge."""
    from openem.scene import rim
    d_b, d_n = np.diff(grid.axes[across].edges), np.diff(grid.axes[normal].edges)

    def cells(d, start, step):
        return [float(d[min(max(start + step * m, 0), d.size - 1)]) for m in range(rim.KEEP)]

    outward = cells(d_b, line if out > 0 else line - 1, out)
    inward = cells(d_b, line - 1 if out > 0 else line, -out)
    above, below = cells(d_n, level, 1), cells(d_n, level - 1, -1)
    d = outward[0]

    def key(v):
        return tuple(round(c / d, 6) for c in v)

    field = rim.rim_field(key(inward), key(outward), *sorted((key(below), key(above))))
    more, edge = rim.rim_weights(field, foil / d)
    area = 0.25 * (d_b[line - 1] + d_b[line]) * (d_n[level - 1] + d_n[level])
    return more * rs / d, edge * rs / d * area


def test_the_rims_of_a_sheet_with_a_thickness():
    from openem.scene import surface
    shape = (14, 13, 9)
    grid = _grid([_uneven(n, s) for n, s in zip(shape, (1, 2, 3))])
    level, i_cells, j_cells = 4, (4, 5, 6, 7, 8), (3, 4, 5, 6, 7, 8)
    pec = _sheet(shape, level, i_cells, j_cells)
    rs, foil = _all(pec, 0.02), _all(pec, 35e-6)
    plain = surface.magnetic_conductivity(grid, pec, rs)
    assert plain.n_edge == 0
    assert surface.magnetic_conductivity(grid, pec, rs, (), _all(pec, 0.0)).n_edge == 0
    loss = surface.magnetic_conductivity(grid, pec, rs, (), foil)

    # the edges on the rim: Ey on the two lines along x where the sheet ends, Ex along y
    edges = {(int(c), *map(int, np.unravel_index(cell, shape))): float(v)
             for c, cell, v in zip(loss.edge_comp, loss.edge_cell, loss.edge_ohm)}
    lo_i, hi_i, lo_j, hi_j = i_cells[0], i_cells[-1] + 1, j_cells[0], j_cells[-1] + 1
    want = ({(1, i, j, level) for i in (lo_i, hi_i) for j in j_cells}
            | {(0, i, j, level) for i in i_cells for j in (lo_j, hi_j)})
    assert set(edges) == want and loss.n_edge == len(want)
    assert all(v > 0 for v in edges.values())

    # each of them gives more loss to the H beyond it, normal to the sheet, and to none else
    before = {(int(c), int(cell)): float(s) for c, cell, s in
              zip(plain.comp, plain.cell, plain.sigma)}
    after = {(int(c), int(cell)): float(s) for c, cell, s in zip(loss.comp, loss.cell, loss.sigma)}
    assert set(after) == set(before)
    changed = {(c, *map(int, np.unravel_index(cell, shape))): after[(c, cell)] - before[(c, cell)]
               for c, cell in after if after[(c, cell)] != before[(c, cell)]}
    assert set(changed) == ({(2, i, j, level) for i in (lo_i - 1, hi_i) for j in j_cells}
                            | {(2, i, j, level) for i in i_cells for j in (lo_j - 1, hi_j)})
    for (line, out, across), h_cell in (
            ((hi_i, 1, 0), lambda j: (2, hi_i, j, level)),
            ((lo_i, -1, 0), lambda j: (2, lo_i - 1, j, level))):
        more, ohm = _rim_by_hand(grid, line, level, across, 2, out, 35e-6, 0.02)
        for j in j_cells:
            assert changed[h_cell(j)] == pytest.approx(more, rel=1e-9)
            assert edges[(1, line, j, level)] == pytest.approx(ohm, rel=1e-9)
    for (line, out, across), h_cell in (
            ((hi_j, 1, 1), lambda i: (2, i, hi_j, level)),
            ((lo_j, -1, 1), lambda i: (2, i, lo_j - 1, level))):
        more, ohm = _rim_by_hand(grid, line, level, across, 2, out, 35e-6, 0.02)
        for i in i_cells:
            assert changed[h_cell(i)] == pytest.approx(more, rel=1e-9)
            assert edges[(0, i, line, level)] == pytest.approx(ohm, rel=1e-9)
    # the term of the faces there is Rs / d; the rim of 35 um foil raises it several times
    d = np.diff(grid.x.edges)[hi_i]
    ratio = after[(2, int(np.ravel_multi_index((hi_i, 5, level), shape)))] / (0.02 / d)
    assert 1.5 < ratio < 12.0

    # a thinner foil loses more at the rim, a thicker one less
    thin = surface.magnetic_conductivity(grid, pec, rs, (), _all(pec, 3.5e-6))
    thick = surface.magnetic_conductivity(grid, pec, rs, (), _all(pec, 350e-6))
    order = np.argsort(loss.edge_cell + loss.edge_comp * np.prod(shape))
    for other, sign in ((thin, 1), (thick, -1)):
        again = np.argsort(other.edge_cell + other.edge_comp * np.prod(shape))
        assert np.all(sign * (other.edge_ohm[again] - loss.edge_ohm[order]) > 0)
        assert sign * (other.sigma.sum() - loss.sigma.sum()) > 0


def test_what_is_not_a_rim():
    from openem.scene import surface
    shape = (14, 13, 9)
    edges = [np.arange(n + 1) * 1e-3 for n in shape]
    grid = _grid(edges)

    def table(pec, grid=grid):
        return surface.magnetic_conductivity(grid, pec, _all(pec, 0.02), (), _all(pec, 35e-6))

    # a block: its edges are corners, not the rim of a sheet
    block = {"ex": _flat(shape, [(i, j, k) for i in range(4, 9) for j in range(3, 10)
                                 for k in (3, 4, 5)]),
             "ey": _flat(shape, [(i, j, k) for i in range(4, 10) for j in range(3, 9)
                                 for k in (3, 4, 5)]),
             "ez": _flat(shape, [(i, j, k) for i in range(4, 10) for j in range(3, 10)
                                 for k in (3, 4)])}
    assert table(block).n_edge == 0

    # two sheets of one plane one cell apart: the two rims of that gap are none, the others are
    left = _sheet(shape, 4, (2, 3, 4, 5), (3, 4, 5, 6, 7, 8))
    right = _sheet(shape, 4, (7, 8, 9, 10), (3, 4, 5, 6, 7, 8))
    both = {key: np.concatenate([left[key], right[key]]) for key in KEYS}
    loss = table(both)
    lines = {int(np.unravel_index(cell, shape)[0]) for c, cell in
             zip(loss.edge_comp, loss.edge_cell) if c == 1}
    assert lines == {2, 11}                  # not the lines 6 and 7 on the two sides of the gap
    assert table(left).n_edge > loss.n_edge / 2

    # a sheet that runs into a wall of the domain or into an absorber has no rim there
    across = {"ex": _flat(shape, [(i, j, 4) for i in range(shape[0]) for j in range(3, 10)]),
              "ey": _flat(shape, [(i, j, 4) for i in range(shape[0]) for j in range(3, 9)]),
              "ez": np.zeros(0, dtype=np.int64)}
    for kinds in (("PML", "PML", "PML"), ("PECBoundary", "PML", "PML")):
        loss = table(across, _grid(edges, kinds))
        assert set(loss.edge_comp.tolist()) == {0}            # only the two rims along x,
        assert loss.n_edge == 2 * (shape[0] - 2)              # less the cells beside the ends

    # a sheet across two periodic axes has no rim at all, and a sheet on a wall has one face
    whole = {"ex": _flat(shape, [(i, j, 4) for i in range(shape[0]) for j in range(shape[1])]),
             "ey": _flat(shape, [(i, j, 4) for i in range(shape[0]) for j in range(shape[1])]),
             "ez": np.zeros(0, dtype=np.int64)}
    assert table(whole, _grid(edges, ("Periodic", "Periodic", "PML"))).n_edge == 0
    floor = _sheet(shape, 0, (4, 5, 6, 7, 8), (3, 4, 5, 6, 7, 8))
    assert table(floor, _grid(edges, ("PML", "PML", "PECBoundary"))).n_edge == 0

    # a single line of edges (a wire) has no sheet beside it
    wire = {"ex": _flat(shape, [(i, 6, 4) for i in range(3, 10)]),
            "ey": np.zeros(0, dtype=np.int64), "ez": np.zeros(0, dtype=np.int64)}
    assert table(wire).n_edge == 0


# ------------------------------------------------------------ 3. the physics

DL = 5e-4
SHAPE = (170, 16, 12)                   # a line along x between walls across y and z
STRIP = (5, 11, 6)                      # the lines along y of its two rims, and its line along z


def _strip_line(rs: float, foil: float, steps: int = 1800, n_pml: int = 12) -> Scene:
    """A strip six cells wide half way between the walls of a box, in a line along x that ends
    in absorbers; a dipole under the strip and two planes, 80 cells apart, that measure the
    power on its way to the far end. ``rs`` is the surface resistance of the strip and ``foil``
    the thickness it stands for (0: none)."""
    from openem.scene import surface
    kinds = ("PML", "PECBoundary", "PECBoundary")
    edges = [np.arange(n + 1) * DL for n in SHAPE]
    grid = _grid(edges, kinds)
    dt = 0.9 * DL / (C0 * math.sqrt(3.0))
    params = cpml.PMLParams(num_layers=n_pml)
    pml = {(0, s): cpml.build(params, DL, s, dt) for s in ("lo", "hi")}
    lo, hi, level = STRIP
    pec = {"ex": _flat(SHAPE, [(i, j, level) for i in range(SHAPE[0]) for j in range(lo, hi + 1)]),
           "ey": _flat(SHAPE, [(i, j, level) for i in range(SHAPE[0]) for j in range(lo, hi)]),
           "ez": np.zeros(0, dtype=np.int64)}
    loss = None
    if rs:
        loss = surface.magnetic_conductivity(grid, pec, _all(pec, rs), (), _all(pec, foil))
    f0 = 1.0e10
    wf = _wave(steps, dt, f0, 3e9)
    middle = (lo + hi) // 2
    dip = PointDipole(component=2, indices=np.array([[30, middle, 2], [30, middle, 3]]),
                      coef=np.array([1.0, 1.0]) / DL ** 3, waveform=wf, magnetic=False)
    freqs = np.array([0.8, 1.0, 1.2]) * f0
    planes = [FluxMonitor(name=name, axis=0, plane_index=i, normal_dir=1, freqs=freqs,
                          source_spectrum=np.ones(3, np.complex128))
              for name, i in (("near", 60), ("far", 140))]
    eps = np.ones(SHAPE)
    return Scene(grid=grid, dt=dt, num_time_steps=steps, shutoff=0.0, eps_ex=eps.copy(),
                 eps_ey=eps.copy(), eps_ez=eps.copy(), pml=pml, dipoles=[dip],
                 pec_ex=pec["ex"], pec_ey=pec["ey"], pec_ez=pec["ez"], surface_loss=loss,
                 flux_monitors=planes)


def _static_decay(rs: float, foil: float) -> tuple[float, float]:
    """The decay of the wave along the strip line from its static field: the potential is 1 on
    the strip and 0 on the walls, E is its difference between neighbours over a cell and H is
    E over eta0, across it. The wave carries ``sum(E^2) d^2 / (2 eta0)`` and a conductor loses
    ``Rs H^2 / 2`` per area. Returns alpha with the rims of the foil and with the faces alone."""
    from openem.scene import rim
    lo, hi, level = STRIP
    held = np.zeros(tuple(n + 1 for n in SHAPE[1:]), dtype=bool)
    held[[0, -1], :] = held[:, [0, -1]] = True
    held[lo:hi + 1, level] = True
    value = np.zeros(held.shape)
    value[lo:hi + 1, level] = 1.0
    psi = _lattice(held.shape, held, value)
    carried = float((np.diff(psi, axis=0) ** 2).sum() + (np.diff(psi, axis=1) ** 2).sum())
    on = np.arange(lo, hi + 1)
    faces = float(((1 - psi[on, level + 1]) ** 2 + (1 - psi[on, level - 1]) ** 2).sum())
    beyond = float((1 - psi[hi + 1, level]) ** 2 + (1 - psi[lo - 1, level]) ** 2)
    current = [3 - psi[j, level + 1] - psi[j, level - 1] - psi[j + s, level]
               for j, s in ((hi, 1), (lo, -1))]
    more, edge = rim.rim_weights(rim.rim_field(ONE, ONE, ONE, ONE), foil / DL)
    with_rims = faces + (1 + more) * beyond + edge * sum(v ** 2 for v in current)
    return (rs * with_rims / (2 * ETA0 * carried * DL),
            rs * (faces + beyond) / (2 * ETA0 * carried * DL))


def _through(sc: Scene, res) -> np.ndarray:
    """The part of the power at the near plane that arrives at the far plane, per frequency."""
    near, far = (flux_mod.plane_flux(res.phasors[name].data, sc.grid, axis=0)
                 for name in ("near", "far"))
    assert np.all(near > 0)
    return far / near


def test_a_wave_along_a_strip_decays_as_its_static_field_says():
    """The strip of 10 um foil on cells of 0.5 mm loses most of its power at its two rims: two
    and a half times what its faces show on the grid. The wave in the solver decays at the rate
    that the static field of the same cross section gives with the terms of the rims in it."""
    rs, foil = 0.5, 10e-6
    want, faces_alone = _static_decay(rs, foil)
    assert want > 2.4 * faces_alone
    length = 80 * DL
    ideal = _strip_line(0.0, 0.0)
    plain = _through(ideal, cpu_solver.run(ideal, use_shutoff=False, verbose=False))
    np.testing.assert_allclose(plain, 1.0, atol=5e-3)            # a perfect strip: no loss
    for thickness, alpha in ((foil, want), (0.0, faces_alone)):
        sc = _strip_line(rs, thickness)
        assert (sc.surface_loss.n_edge > 0) == (thickness > 0)
        lossy = _through(sc, cpu_solver.run(sc, use_shutoff=False, verbose=False))
        got = -np.log(lossy / plain) / (2 * length)
        np.testing.assert_allclose(got, alpha, rtol=0.01)          # 0.04 to 0.15 % in practice


def _film(factor: float = 3000.0, steps: int = 1200) -> Scene:
    """The strip line of foil with the resistance of its rim edges times ``factor``: 3000 makes
    them edges that hardly conduct within a step, ``edge_ohm eps0 / dt`` of 4.4."""
    sc = _strip_line(0.5, 10e-6, steps=steps)
    loss = sc.surface_loss
    return dataclasses.replace(sc, surface_loss=dataclasses.replace(
        loss, edge_ohm=loss.edge_ohm * factor))


def test_a_rim_that_hardly_conducts_does_not_run_away(monkeypatch):
    """A metal edge on a rim is ``E = edge_ohm curl H``, which leaves out what the
    permittivity at the edge takes of the current. Once the resistance is large against that
    share the update runs away, so such an edge charges its permittivity too: the run stays
    finite and the strip loses between 4 and 10 % of its power on the way, of the size of
    what the foil loses."""
    from openem import model

    sc = _strip_line(0.5, 10e-6, steps=1200)
    loss = sc.surface_loss
    assert np.all(sc.rim_eps() == 1.0)
    ca, cb = loss.edge_coeffs(sc.dt, sc.rim_eps())
    assert not ca.any() and np.array_equal(cb, loss.edge_ohm)       # a metal: as it always was

    film = _film()
    h = film.surface_loss.edge_ohm * cpml.EPSILON_0 / film.dt
    assert 4.0 < h.min() and h.max() < 5.0
    ca, cb = film.surface_loss.edge_coeffs(film.dt, film.rim_eps())
    np.testing.assert_allclose(ca, h / (1 + h))
    np.testing.assert_allclose(cb, film.surface_loss.edge_ohm / (1 + h))
    through = _through(film, cpu_solver.run(film, use_shutoff=False, verbose=False))
    assert np.all(through > 0.90) and np.all(through < 0.96)        # 0.94, 0.93, 0.91

    monkeypatch.setattr(model, "RIM_STIFF", math.inf)               # the update of a metal edge
    with np.errstate(all="ignore"):
        res = cpu_solver.run(film, use_shutoff=False, verbose=False, return_fields=True)
    assert not np.isfinite(res.fields["Ex"]).all()


def test_a_strip_of_a_film_does_not_run_away(monkeypatch):
    """A strip of 2000 ohm per square: its faces are stiff as well as its rims. The decrement
    before the curl stands for a permeability four times lower beside the rims, too fast for
    the time step; stepped after the curl, with the curl taking its share, the run stays
    finite."""
    from openem import model

    sc = _strip_line(2000.0, 10e-6, steps=1200)
    loss = sc.surface_loss
    a = loss.sigma * sc.dt / (2 * cpml.MU_0)
    assert a.min() > 1.0 and a.max() > 4.0 and loss.after_curl(sc.dt)
    res = cpu_solver.run(sc, use_shutoff=False, verbose=False, return_fields=True)
    fields = np.concatenate([np.asarray(res.fields[n]).reshape(-1) for n in ("Ex", "Ez", "Hy")])
    assert np.isfinite(fields).all() and np.abs(fields).max() > 0

    monkeypatch.setattr(model, "FACE_STIFF", math.inf)              # the decrement of a metal
    assert not loss.after_curl(sc.dt)
    with np.errstate(all="ignore"):
        res = cpu_solver.run(sc, use_shutoff=False, verbose=False, return_fields=True)
    assert not np.isfinite(res.fields["Ez"]).all()


def test_the_rim_gives_the_same_answer_on_the_gpu_solver():
    pytest.importorskip("cupy")
    from openem import solver
    from openem.device import Kernels
    sc = _strip_line(0.5, 10e-6, steps=700)
    gpu = solver.run(sc, num_steps=700, use_shutoff=False, kernels=Kernels(), verbose=False,
                     return_fields=True)
    cpu = cpu_solver.run(sc, num_steps=700, use_shutoff=False, verbose=False, return_fields=True)
    # the spectra at the two planes agree as far as single precision goes; the fields at the end
    # of the run carry the rounding of 700 steps, a part in ten thousand with or without loss
    for name in ("near", "far"):
        a, b = gpu.phasors[name].data, cpu.phasors[name].data
        assert np.linalg.norm(a - b) < 1e-6 * np.linalg.norm(a), name
    for name in ("Ez", "Hy"):
        a, b = np.asarray(gpu.fields[name]), np.asarray(cpu.fields[name])
        assert np.linalg.norm(a) > 0
        assert np.linalg.norm(a - b) < 3e-4 * np.linalg.norm(a), name
    # the E along the rim is its resistance times its current, the same in both solvers, and
    # E is zero on the rest of the strip
    lo, hi, level = STRIP
    ex, other = np.asarray(gpu.fields["Ex"]), np.asarray(cpu.fields["Ex"])
    on_rims = ex[:, [lo, hi], level]
    assert np.abs(on_rims[20:150]).max() > 0
    assert np.linalg.norm(on_rims - other[:, [lo, hi], level]) < 1e-4 * np.linalg.norm(on_rims)
    assert np.abs(ex[:, lo + 1:hi, level]).max() == 0
    # and the rims are in the GPU run: without them the fields differ by more than rounding
    faces = dataclasses.replace(sc, surface_loss=_strip_line(0.5, 0.0, steps=10).surface_loss)
    other = solver.run(faces, num_steps=700, use_shutoff=False, kernels=Kernels(), verbose=False,
                       return_fields=True)
    a, b = np.asarray(gpu.fields["Hz"]), np.asarray(other.fields["Hz"])
    assert np.linalg.norm(a - b) > 1e-3 * np.linalg.norm(b)
    # rim edges that hardly conduct: the same update in both solvers
    film = _film(steps=700)
    gpu = solver.run(film, num_steps=700, use_shutoff=False, kernels=Kernels(), verbose=False,
                     return_fields=True)
    cpu = cpu_solver.run(film, num_steps=700, use_shutoff=False, verbose=False,
                         return_fields=True)
    for name in ("Ez", "Hy"):
        a, b = np.asarray(gpu.fields[name]), np.asarray(cpu.fields[name])
        assert np.linalg.norm(a) > 0
        assert np.linalg.norm(a - b) < 3e-4 * np.linalg.norm(a), name
    a, b = (np.asarray(f.fields["Ex"])[:, [lo, hi], level] for f in (gpu, cpu))
    assert np.linalg.norm(a) > 100 * np.linalg.norm(on_rims)        # they hold a field now
    assert np.linalg.norm(a - b) < 1e-4 * np.linalg.norm(a)


def test_the_edges_survive_the_scene_file_and_must_be_conducting(tmp_path):
    sc = _strip_line(0.5, 10e-6, steps=10)
    back = serialize.load(serialize.save(sc, tmp_path / "scene.npz"))
    for name in ("comp", "cell", "sigma", "edge_comp", "edge_cell", "edge_ohm"):
        np.testing.assert_array_equal(getattr(back.surface_loss, name),
                                      getattr(sc.surface_loss, name))
    assert back.surface_loss.n_edge == 2 * (SHAPE[0] - 2)     # less the cells beside the two ends
    faces = _strip_line(0.5, 0.0, steps=10)
    assert serialize.load(serialize.save(faces, tmp_path / "faces.npz")).surface_loss.n_edge == 0

    # an edge on a rim that is no conducting cell is refused
    loss = sc.surface_loss
    wrong = dataclasses.replace(loss, edge_cell=loss.edge_cell + 2)       # two lines above
    with pytest.raises(ValueError, match="not a perfectly conducting cell"):
        cpu_solver.run(dataclasses.replace(sc, surface_loss=wrong), num_steps=2,
                       use_shutoff=False, verbose=False)


# ------------------------------------------------------------ 4. from a simulation

MM = 1e3                                # micrometres in a millimetre


def test_the_thickness_of_a_lossy_metal(monkeypatch):
    td = pytest.importorskip("tidy3d")
    from openem.scene import from_simulation, surface
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")

    def sim(strip_medium, other_medium):
        def sheet(z, y, width, medium):
            return td.Structure(geometry=td.Box(center=(0, y * MM, z * MM),
                                                size=(td.inf, width * MM, 0)), medium=medium)

        return td.Simulation(
            size=(12 * MM, 12 * MM, 6 * MM), center=(0, 0, 1.5 * MM),
            grid_spec=td.GridSpec.uniform(dl=0.5 * MM),
            structures=[sheet(0.0, 0, 12, td.PECMedium()), sheet(1.0, 0, 3, strip_medium),
                        sheet(2.5, 3, 3, other_medium)],
            sources=[td.PointDipole(center=(0, 0, 0.5 * MM), polarization="Ez",
                                    source_time=td.GaussianPulse(freq0=5e9, fwidth=2e9))],
            monitors=[td.FieldMonitor(center=(0, 0, 0.5 * MM), size=(td.inf, td.inf, 0),
                                      freqs=[5e9], name="f")],
            run_time=2e-10, boundary_spec=td.BoundarySpec.all_sides(td.PML()))

    band = (4e9, 6e9)
    bare = td.LossyMetalMedium(conductivity=58.0, frequency_range=band)
    foil = td.LossyMetalMedium(conductivity=58.0, frequency_range=band, thickness=35.0)
    assert surface.foil_thickness(bare) == 0.0
    assert surface.foil_thickness(foil) == pytest.approx(35e-6)
    # 35 um is 37 skin depths at 5 GHz: the surface resistance is that of a thick conductor
    assert surface.surface_resistance(foil) == pytest.approx(surface.surface_resistance(bare),
                                                             rel=1e-6)

    without = from_simulation(sim(bare, bare))
    assert without.surface_loss.n_edge == 0
    mixed = from_simulation(sim(foil, bare))            # the strip with a thickness, the other none
    loss, shape = mixed.surface_loss, mixed.shape
    assert loss.n_edge > 0
    z = mixed.grid.z.edges
    level = int(np.argmin(np.abs(z - z[np.argmin(np.abs(z))] - 1.0e-3)))
    k = np.unravel_index(loss.edge_cell, shape)[2]
    assert set(k.tolist()) == {level}                    # the rims of the strip alone
    assert set(loss.edge_comp.tolist()) == {0}           # which runs along x into the absorbers
    assert set(map(int, loss.edge_cell)) <= set(map(int, mixed.pec_ex))
    np.testing.assert_array_equal(mixed.pec_ex, without.pec_ex)
    # nothing but the H beyond those rims has changed
    assert np.array_equal(loss.comp, without.surface_loss.comp)
    assert np.array_equal(loss.cell, without.surface_loss.cell)
    raised = loss.sigma != without.surface_loss.sigma
    assert raised.sum() == loss.n_edge and np.all(loss.comp[raised] == 2)
    assert np.all(loss.sigma[raised] > without.surface_loss.sigma[raised])


def test_a_description_with_the_thickness_of_a_foil():
    from openem import em
    from openem import spec as sp

    def line(metal, strip=3.0, band=(4, 6)):
        return {
            "unit": "mm", "frequency": {"min": band[0], "max": band[1], "unit": "GHz"},
            "materials": {"board": {"permittivity": 4.4}, "copper": metal},
            "objects": [
                {"name": "board", "shape": "box", "material": "board",
                 "center": [0, 0, 0.8], "size": [30, 20, 1.6]},
                {"name": "ground", "shape": "box", "material": "copper",
                 "center": [0, 0, 0], "size": [30, 20, 0]},
                {"name": "strip", "shape": "box", "material": "copper",
                 "center": [0, 0, 1.6], "size": [30, strip, 0]}],
            "ports": [{"name": "p1", "center": [-12, 0, 0.8], "size": [3, 0, 1.6],
                       "voltage_axis": "z", "impedance": 50}],
        }

    built = sp.build(line({"conductivity": 5.8e7, "thickness": 0.035}))
    strip = {s.name: s.medium for s in built.sim.structures}["strip"]
    assert type(strip) is em.LossyMetalMedium and strip.thickness == pytest.approx(35.0)
    told = [t for t in built.notes if "surface resistance" in t]
    assert len(told) == 1 and "foil 0.035 mm thick" in told[0]
    assert not [t for t in built.warnings if "copper" in t]

    # without a thickness the builder says what the strip loses too little and how to give one
    bare = sp.build(line({"conductivity": 5.8e7}))
    assert {s.name: s.medium for s in bare.sim.structures}["strip"].thickness is None
    warned = [t for t in bare.warnings if "rim of a sheet" in t]
    assert len(warned) == 1 and '"thickness": 0.035' in warned[0]

    # a foil of a few skin depths (1.9 of them at 4 GHz): the note names the surface resistance
    # of that foil, 4 % below that of a thick conductor at 5 GHz, and the builder warns
    thin = sp.build(line({"conductivity": 5.8e7, "thickness": 0.002}))
    warned = [t for t in thin.warnings if "skin depths" in t]
    assert len(warned) == 1 and "rough estimate" in warned[0] and "1.9 skin depths" in warned[0]
    told = [t for t in thin.notes if "surface resistance" in t]
    assert len(told) == 1 and "17.8 milliohm" in told[0]
    assert "film" not in warned[0]
    wide = sp.build(line({"conductivity": 5.8e7, "thickness": 0.2}))
    warned = [t for t in wide.warnings if "not thin against" in t]
    assert len(warned) == 1 and "(10 %)" in warned[0]

    # a film: 0.1 um of 2e5 S/m is 50 ohm per square, which is no wall. Both loss models say so
    for loss in ("narrowband", "wideband"):
        film = sp.build({**line({"conductivity": 2e5, "thickness": 0.0001}), "loss": loss})
        warned = [t for t in film.warnings if "skin depths" in t]
        assert len(warned) == 1 and "At 50 ohm per square it is a film" in warned[0]
        assert "(21 % of a wave that meets it head on)" in warned[0]
    assert sp.FILM_OHM == 4.0

    # a thickness goes with a metal, and is above zero
    for metal, text in (({"permittivity": 4.0, "thickness": 0.035}, "goes with a conductivity"),
                        ({"conductivity": 5.8e7, "thickness": 0.0}, "greater than 0"),
                        ({"pec": True, "thickness": 0.035}, "no other property")):
        with pytest.raises(sp.SpecError, match=text):
            sp.normalize(line(metal))
    assert sp.material_label({"conductivity": 5.8e7, "thickness": 0.035}).endswith(
        "thickness 0.035")


def test_a_foil_drawn_with_its_thickness():
    """A box of metal as thick as a foil gets no rim and no edge correction: the builder says
    what that costs and how to write a sheet with a thickness in its place."""
    from openem import spec as sp

    def line(metal, foil=0.035, **mesh):
        return {
            "unit": "mm", "frequency": {"min": 4, "max": 6, "unit": "GHz"},
            "materials": {"board": {"permittivity": 4.4}, "copper": metal},
            "objects": [
                {"name": "board", "shape": "box", "material": "board",
                 "center": [0, 0, 0.8], "size": [30, 20, 1.6]},
                {"name": "ground", "shape": "box", "material": "copper",
                 "center": [0, 0, -foil / 2], "size": [30, 20, foil]},
                {"name": "strip", "shape": "box", "material": "copper",
                 "center": [0, 0, 1.6 + foil / 2], "size": [30, 3, foil]}],
            "ports": [{"name": "p1", "center": [-12, 0, 0.8], "size": [3, 0, 1.6],
                       "voltage_axis": "z", "impedance": 50}],
            **({"mesh": mesh} if mesh else {}),
        }

    def said(description):
        return [t for t in sp.build(description).warnings if "drawn with its thickness" in t]

    # the grid gives so thin a box no cell of its own: it keeps a line on one of its faces
    built = sp.build(line({"conductivity": 5.8e7}))
    z = np.asarray(built.sim.grid.boundaries.to_dict["z"]) * 1e-3
    assert np.sum((z > -0.0351) & (z < 0.0001)) == 1 and np.sum((z > 1.5999) & (z < 1.6351)) == 1
    copper = said(line({"conductivity": 5.8e7}))
    assert len(copper) == 1
    assert copper[0].startswith("mesh: 'ground' and 'strip' (copper) are boxes 0.035 mm thick, "
                                "thinner than the cells of the grid there")
    assert "cannot draw as a body" in copper[0] and "50 ohm" not in copper[0]
    assert copper[0].endswith('and give the material "thickness": 0.035.')
    # with a cell of its own: what the cases strip_block_* of the validation found
    one = {"strip": [0, 0, 1], "ground": [0, 0, 1]}
    layer = said(line({"conductivity": 5.8e7}, min_cells=one))
    assert len(layer) == 1 and "loses a third to nearly a half too little" in layer[0]
    assert "by 8 % with 6 cells across the strip and 2 % with 24" in layer[0]
    assert '"corners": true' in layer[0] and "no wider than it is thick" in layer[0]
    # with the field at its edges accounted for, only cells that are too wide for it are worth a word
    edges = {"conformal": True, "corners": True}
    wide = said(line({"conductivity": 5.8e7}, min_cells=one, **edges))
    assert len(wide) == 1 and "wants them no wider" in wide[0] and "50 ohm" not in wide[0]
    assert not said(line({"conductivity": 5.8e7}, foil=0.1, min_cells=one,
                         max_step={"strip": [0.1, 0.1, 0.1], "ground": [0.1, 0.1, 0.1]}, **edges))
    assert "shorten the time step of the whole run" in layer[0]
    assert layer[0].endswith('and give the material "thickness": 0.035.')
    # a metal that has its thickness already is not asked for it again
    foil = said(line({"conductivity": 5.8e7, "thickness": 0.035}, min_cells=one))
    assert len(foil) == 1 and "Draw a sheet instead" in foil[0] and '"thickness"' not in foil[0]
    # a perfect conductor loses nothing and takes no thickness
    ideal = said(line({"pec": True}, min_cells=one))
    assert len(ideal) == 1 and "loses" not in ideal[0] and '"thickness"' not in ideal[0]
    assert "the impedance of such a strip comes out below that of a sheet, by 8 %" in ideal[0]
    assert ideal[0].endswith("(the face towards the board).")
    # a strip a sixth as thick as it is wide is a bar, not a foil: only the ground plane, which
    # is as thick and far wider, is named; a foil with three cells across it is left alone
    bar = said(line({"conductivity": 5.8e7}, foil=0.5))
    assert len(bar) == 1 and bar[0].startswith("mesh: 'ground' (copper) is a box 0.5 mm thick")
    assert not said(line({"conductivity": 5.8e7},
                         min_cells={"strip": [0, 0, 3], "ground": [0, 0, 3]}))
    # and so are sheets
    flat = line({"conductivity": 5.8e7, "thickness": 0.035}, foil=0.0)
    assert not said(flat)
