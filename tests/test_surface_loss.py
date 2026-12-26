# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The loss on the faces of conductors with a finite conductivity (openem.scene.surface).

1. The table: which H components get a magnetic conductivity, and how much, stated edge by edge;
   and a wall that the grid draws in steps.
2. The physics: a wave between two lossy plates decays as the closed form says.
3. The two solvers agree, and the table survives the scene file.
4. From a simulation and from a description: a metal with a finite conductivity is a lossy
   metal, a sheet of it is no longer dropped, and a perfect conductor is what it was.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from openem import cpml, cpu_solver, serialize
from openem import flux as flux_mod
from openem.grid import Axis, Grid
from openem.model import FluxMonitor, PointDipole, Scene, SurfaceLoss
from openem.waveform import Waveform

C0 = cpml.C_0
ETA0 = cpml.MU_0 * C0
PML3 = ("PML", "PML", "PML")
KEYS = ("ex", "ey", "ez")


# ------------------------------------------------------------ building blocks

def _grid(edges, kinds=PML3) -> Grid:
    return Grid(*(Axis(np.asarray(e, dtype=np.float64), k, k) for e, k in zip(edges, kinds)))


def _uneven(n: int, seed: int, dl: float = 1e-3) -> np.ndarray:
    d = np.random.default_rng(seed).uniform(0.7, 1.4, n) * dl
    return np.concatenate([[0.0], np.cumsum(d)])


def _flat(shape, cells) -> np.ndarray:
    return np.array([np.ravel_multi_index(c, shape) for c in cells], dtype=np.int64)


def _none() -> np.ndarray:
    return np.zeros(0, dtype=np.int64)


def _sheet(shape, k, i_cells, j_cells) -> dict:
    """The conducting cells of a sheet on the grid line ``k`` along z that covers the cells
    ``i_cells`` along x and ``j_cells`` along y."""
    ex = [(i, j, k) for i in i_cells for j in (*j_cells, j_cells[-1] + 1)]
    ey = [(i, j, k) for i in (*i_cells, i_cells[-1] + 1) for j in j_cells]
    return {"ex": _flat(shape, ex), "ey": _flat(shape, ey), "ez": _none()}


def _by_hand(grid: Grid, pec: dict, rs: dict, periodic=(False, False, False)) -> dict:
    """The rule edge by edge. The edge E_a at (i, j, k) lies on the cell faces of four H
    components: with b and c the two axes after a, H_c here and one cell back along b, and H_b
    here and one cell back along c. Each of them takes ``Rs / d`` with d the size of its own cell
    along the axis that was stepped. The four edges of an H component are two pairs, the edges
    of a pair a cell apart along one axis; a pair whose two edges both conduct gives nothing
    when an edge of the other pair conducts as well (all four: the component takes none)."""
    shape = grid.shape
    d = [np.diff(a.edges) for a in grid.axes]
    conducting = [set(map(tuple, np.column_stack(np.unravel_index(pec[key], shape)).tolist()))
                  for key in KEYS]
    parts: dict = {}               # (component, cell) -> {the axis its pair is apart along: sum}
    for a, key in enumerate(KEYS):
        b, c = (a + 1) % 3, (a + 2) % 3
        cells = np.column_stack(np.unravel_index(pec[key], shape)).tolist()
        for at, value in zip(cells, rs[key]):
            if value == 0:
                continue
            for comp, stepped in ((c, b), (b, c)):
                for back in (0, 1):
                    h = list(at)
                    h[stepped] -= back
                    if h[stepped] < 0:
                        if not periodic[stepped]:
                            continue
                        h[stepped] += shape[stepped]
                    pairs = parts.setdefault((comp, *h), {})
                    pairs[stepped] = pairs.get(stepped, 0.0) + value / d[stepped][h[stepped]]

    def step(cell, axis):
        cell = list(cell)
        cell[axis] += 1
        if cell[axis] == shape[axis]:
            if not periodic[axis]:
                return None
            cell[axis] = 0
        return tuple(cell)

    def conducts(axis, cell) -> bool:
        return cell is not None and cell in conducting[axis]

    out: dict = {}
    for hk, pairs in parts.items():
        comp, cell = hk[0], tuple(hk[1:])
        u, v = (comp + 1) % 3, (comp + 2) % 3
        apart = {v: (conducts(u, cell), conducts(u, step(cell, v))),
                 u: (conducts(v, cell), conducts(v, step(cell, u)))}
        total = sum(value for axis, value in pairs.items()
                    if not (all(apart[axis]) and any(apart[u if axis == v else v])))
        if total:
            out[hk] = total
    return out


def _as_dict(loss: SurfaceLoss, shape) -> dict:
    cells = np.unravel_index(loss.cell, shape)
    assert np.all(loss.sigma > 0)
    out = {(int(c), int(i), int(j), int(k)): float(s)
           for c, i, j, k, s in zip(loss.comp, *cells, loss.sigma)}
    assert len(out) == loss.n_entry                         # a pair (comp, cell) appears once
    return out


def _same(got: dict, want: dict) -> None:
    assert set(got) == set(want)
    for key, value in want.items():
        assert got[key] == pytest.approx(value, rel=1e-12), key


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


# ------------------------------------------------------------ 1. the table

def test_a_sheet_gives_its_loss_to_the_h_around_each_of_its_edges():
    pytest.importorskip("tidy3d")
    from openem.scene import surface
    shape = (7, 6, 5)
    grid = _grid([_uneven(n, s) for n, s in zip(shape, (1, 2, 3))])
    pec = _sheet(shape, 2, (2, 3, 4), (1, 2, 3))
    rs = {key: np.full(pec[key].size, 0.02) for key in pec}
    got = _as_dict(surface.magnetic_conductivity(grid, pec, rs), shape)
    _same(got, _by_hand(grid, pec, rs))

    dx, dy, dz = (np.diff(a.edges) for a in grid.axes)
    assert got[(0, 3, 2, 2)] == pytest.approx(0.02 / dz[2])      # Hx above the sheet
    assert got[(0, 3, 2, 1)] == pytest.approx(0.02 / dz[1])      # and below it
    assert got[(1, 3, 2, 2)] == pytest.approx(0.02 / dz[2])      # Hy above the sheet
    assert got[(0, 2, 2, 2)] == pytest.approx(0.02 / dz[2])      # above its rim: the same
    assert got[(2, 1, 2, 2)] == pytest.approx(0.02 / dx[1])      # Hz in its plane, off the rim
    assert got[(2, 3, 0, 2)] == pytest.approx(0.02 / dy[0])
    assert not any(key[0] == 2 and 2 <= key[1] <= 4 and 1 <= key[2] <= 3 for key in got)  # on it
    assert {key[3] for key in got if key[0] < 2} == {1, 2}       # only the cells that touch it


def test_a_perfect_conductor_beside_a_lossy_one_has_no_loss():
    pytest.importorskip("tidy3d")
    from openem.scene import surface
    shape = (9, 6, 5)
    grid = _grid([_uneven(n, s) for n, s in zip(shape, (4, 5, 6))])
    lossy, perfect = _sheet(shape, 2, (1, 2), (1, 2, 3)), _sheet(shape, 3, (5, 6), (1, 2, 3))
    pec = {key: np.concatenate([lossy[key], perfect[key]]) for key in lossy}
    rs = {key: np.concatenate([np.full(lossy[key].size, 0.5), np.zeros(perfect[key].size)])
          for key in lossy}
    got = _as_dict(surface.magnetic_conductivity(grid, pec, rs), shape)
    _same(got, _by_hand(grid, pec, rs))
    _same(got, _by_hand(grid, lossy, {key: np.full(lossy[key].size, 0.5) for key in lossy}))
    assert surface.magnetic_conductivity(grid, pec, {k: 0.0 * v for k, v in rs.items()}) is None


def test_a_block_loses_on_its_outside_only():
    pytest.importorskip("tidy3d")
    from openem.scene import surface
    shape = (8, 8, 8)
    grid = _grid([np.arange(n + 1) * 1e-3 for n in shape])
    lines, cells = slice(2, 6), slice(2, 5)        # the grid lines 2..5 bound the cells 2..4
    masks = {key: np.zeros(shape, dtype=bool) for key in KEYS}
    masks["ex"][cells, lines, lines] = True
    masks["ey"][lines, cells, lines] = True
    masks["ez"][lines, lines, cells] = True
    pec = {key: np.flatnonzero(m.ravel()) for key, m in masks.items()}
    rs = {key: np.full(v.size, 1.0) for key, v in pec.items()}
    got = _as_dict(surface.magnetic_conductivity(grid, pec, rs), shape)
    _same(got, _by_hand(grid, pec, rs))
    for c, i, j, k in got:
        at = (i, j, k)
        # H_c lies on a grid line along c and in a cell along the other two axes
        inside = all(2 <= at[a] <= (5 if a == c else 4) for a in range(3))
        assert not inside, (c, i, j, k)
    assert got[(0, 3, 3, 5)] == pytest.approx(1.0 / 1e-3)        # just above the top face
    assert got[(1, 3, 3, 1)] == pytest.approx(1.0 / 1e-3)        # just below the bottom face
    assert got[(2, 1, 3, 3)] == pytest.approx(1.0 / 1e-3)        # beside a side face


def test_a_conducting_wall_of_the_domain_counts_as_a_conductor():
    pytest.importorskip("tidy3d")
    from openem.scene import surface
    shape = (6, 6, 6)
    grid = _grid([np.arange(n + 1) * 1e-3 for n in shape], ("PECBoundary",) * 3)
    # a block from the grid line 3 along x to the high wall, across all of y and z
    every = range(6)
    block = {"ex": _flat(shape, [(i, j, k) for i in (3, 4, 5) for j in every for k in every]),
             "ey": _flat(shape, [(i, j, k) for i in (3, 4, 5) for j in every for k in every]),
             "ez": _flat(shape, [(i, j, k) for i in (3, 4, 5) for j in every for k in every])}
    rs = {key: np.full(v.size, 0.5) for key, v in block.items()}
    got = _as_dict(surface.magnetic_conductivity(grid, block, rs), shape)
    # only the H beside its one free face, less those on a wall, which are normal to it
    assert set(got) == ({(1, 2, j, k) for j in range(1, 6) for k in every}
                        | {(2, 2, j, k) for j in every for k in range(1, 6)})
    assert all(v == pytest.approx(0.5 / 1e-3) for v in got.values())

    # a sheet on the low wall loses on the side that faces the domain, and has no rim there
    sheet = _sheet(shape, 0, (1, 2, 3), (2, 3))
    rs = {key: np.full(v.size, 0.2) for key, v in sheet.items()}
    got = _as_dict(surface.magnetic_conductivity(grid, sheet, rs), shape)
    assert set(got) == ({(0, i, j, 0) for i in (1, 2, 3, 4) for j in (2, 3)}
                        | {(1, i, j, 0) for i in (1, 2, 3) for j in (2, 3, 4)})
    assert all(v == pytest.approx(0.2 / 1e-3) for v in got.values())

    # the outer side of an absorber holds the tangential E at zero in the same way
    absorbing = _grid([np.arange(n + 1) * 1e-3 for n in shape],
                      ("PECBoundary", "PECBoundary", "PML"))
    rs = {key: np.full(v.size, 0.5) for key, v in block.items()}
    assert set(_as_dict(surface.magnetic_conductivity(absorbing, block, rs), shape)) == (
        {(1, 2, j, k) for j in range(1, 6) for k in every}
        | {(2, 2, j, k) for j in every for k in range(1, 6)})


def test_a_sheet_across_periodic_axes_has_no_rim_and_a_wire_loses_too():
    pytest.importorskip("tidy3d")
    from openem.scene import surface
    shape = (6, 5, 8)
    edges = [np.arange(n + 1) * 1e-3 for n in shape]
    grid = _grid(edges, ("Periodic", "Periodic", "PML"))
    every = _flat(shape, [(i, j, 4) for i in range(shape[0]) for j in range(shape[1])])
    pec = {"ex": every, "ey": every.copy(), "ez": _none()}
    rs = {key: np.full(v.size, 3.0) for key, v in pec.items()}
    got = _as_dict(surface.magnetic_conductivity(grid, pec, rs), shape)
    _same(got, _by_hand(grid, pec, rs, periodic=(True, True, False)))
    assert len(got) == 2 * 2 * shape[0] * shape[1]               # Hx and Hy, above and below
    assert all(v == pytest.approx(3.0 / 1e-3) for v in got.values())

    # one line of edges along z: the four H components around every edge of it
    grid = _grid(edges)
    wire = {"ex": _none(), "ey": _none(), "ez": _flat(shape, [(3, 2, k) for k in range(2, 6)])}
    rs = {key: np.full(v.size, 0.1) for key, v in wire.items()}
    got = _as_dict(surface.magnetic_conductivity(grid, wire, rs), shape)
    _same(got, _by_hand(grid, wire, rs))
    assert set(got) == {(c, i, j, k) for k in range(2, 6)
                        for c, i, j in ((0, 3, 2), (0, 3, 1), (1, 3, 2), (1, 2, 2))}


def test_a_pair_of_conducting_edges_is_a_gap_or_the_inside_of_the_conductor():
    """Two conducting edges a cell apart are the walls of a gap while the other two edges of
    the H component are free. Beside a conducting edge of the other pair they are the inside
    of a conductor that the masks draw in steps, and count for nothing."""
    pytest.importorskip("tidy3d")
    from openem.scene import surface
    shape = (8, 9, 8)
    grid = _grid([_uneven(n, s) for n, s in zip(shape, (7, 8, 9))])
    dx, dy, dz = (np.diff(a.edges) for a in grid.axes)

    # two sheets one cell apart: the H between them takes both
    low, high = _sheet(shape, 3, (2, 3, 4), (2, 3, 4)), _sheet(shape, 4, (2, 3, 4), (2, 3, 4))
    gap = {key: np.concatenate([low[key], high[key]]) for key in low}
    rs = {key: np.full(v.size, 0.3) for key, v in gap.items()}
    got = _as_dict(surface.magnetic_conductivity(grid, gap, rs), shape)
    _same(got, _by_hand(grid, gap, rs))
    assert got[(0, 3, 3, 3)] == pytest.approx(2 * 0.3 / dz[3])

    # a block whose face across y lies on the grid line 5. Where the true face lies before the
    # middle of the cell in front of it, the Ey edges that reach the block from the line 4
    # conduct too (every component is sampled at its own place): the face still counts once
    lines, cells = slice(1, 7), slice(1, 6)
    masks = {key: np.zeros(shape, dtype=bool) for key in KEYS}
    masks["ex"][cells, 5:8, lines] = True
    masks["ey"][lines, 5:7, lines] = True
    masks["ez"][lines, 5:8, cells] = True
    masks["ey"][2:5, 4, lines] = True
    pec = {key: np.flatnonzero(m.ravel()) for key, m in masks.items()}
    rs = {key: np.full(v.size, 0.3) for key, v in pec.items()}
    got = _as_dict(surface.magnetic_conductivity(grid, pec, rs), shape)
    _same(got, _by_hand(grid, pec, rs))
    for i in range(1, 7):
        for k in range(1, 6):
            assert got[(0, i, 4, k)] == pytest.approx(0.3 / dy[4]), (i, k)      # Hx before it
    # Hz before the face: to the Hz at their side, the edges that reach the block are a step
    assert got[(2, 5, 4, 3)] == pytest.approx(0.3 / dy[4])
    assert got[(2, 1, 4, 3)] == pytest.approx(0.3 / dy[4] + 0.3 / dx[1])
    assert got[(2, 4, 4, 3)] == pytest.approx(0.3 / dy[4] + 0.3 / dx[4])
    assert got[(2, 3, 4, 3)] == pytest.approx(0.3 / dy[4])       # both of its Ey edges conduct


def _round_cavity(n: int, radius: float = 12e-3, height: float = 10e-3):
    """A round cavity along z in metal, ``n`` cells across, as the scene samples it: every E
    component at its own place, the edges on the two end planes conducting.

    Returns:
        ``(grid, pec, masks, k0, k1)``; the air lies between the grid lines ``k0`` and ``k1``.
    """
    d, nz = 2 * radius / n, 2 * n // 5
    dz = height / nz
    x = d * (np.arange(n + 5) - n // 2 - 2)
    z = dz * (np.arange(nz + 5) - 2)
    centres = [0.5 * (x[1:] + x[:-1])] * 2 + [0.5 * (z[1:] + z[:-1])]
    lines = [x[:-1], x[:-1], z[:-1]]
    masks = {}
    for a, key in enumerate(KEYS):
        px, py, pz = np.meshgrid(*(centres[b] if b == a else lines[b] for b in range(3)),
                                 indexing="ij")
        end = 0.0 if a == 2 else 0.5 * dz
        air = (px ** 2 + py ** 2 <= radius ** 2 * (1 + 1e-9)) & (pz > end) & (pz < height - end)
        masks[key] = ~air
    grid = _grid([x, x.copy(), z], ("PECBoundary",) * 3)
    pec = {key: np.flatnonzero(m.ravel()).astype(np.int64) for key, m in masks.items()}
    return grid, pec, masks, 2, nz + 2


def _q_of_the_tm010_mode(grid, masks, loss: SurfaceLoss, k0: int, k1: int) -> float:
    """Quality factor that a loss table gives the lowest mode of a cavity whose section does not
    change along z: the mode of the difference equations for Ez on the grid lines (zero where
    the Ez edges conduct), the H components that follow from it, and the table."""
    x, y, z = (np.asarray(a.edges) for a in grid.axes)
    dx, dy, dz = np.diff(x), np.diff(y), np.diff(z)
    round_x, round_y = (np.r_[v[0], 0.5 * (v[1:] + v[:-1])] for v in (dx, dy))   # round a line
    free = ~masks["ez"][:, :, (k0 + k1) // 2]
    at = np.argwhere(free)
    index = -np.ones(free.shape, dtype=int)
    index[free] = np.arange(at.shape[0])
    m = np.zeros((at.shape[0],) * 2)
    for me, (i, j) in enumerate(at):
        for ii, jj, coupling in (
                (i + 1, j, round_y[j] / dx[i]), (i - 1, j, round_y[j] / dx[i - 1]),
                (i, j + 1, round_x[i] / dy[j]), (i, j - 1, round_x[i] / dy[j - 1])):
            m[me, me] += coupling
            if free[ii, jj]:
                m[me, index[ii, jj]] = -coupling
    scale = 1 / np.sqrt(round_x[at[:, 0]] * round_y[at[:, 1]])
    k2, vectors = np.linalg.eigh(m * scale[:, None] * scale[None, :])
    ez = np.zeros(free.shape)
    ez[free] = vectors[:, 0] * scale
    energy = [np.zeros(free.shape), np.zeros(free.shape)]         # H^2 times the area it has
    energy[0][:, :-1] = ((ez[:, 1:] - ez[:, :-1]) / dy[:-1]) ** 2 * round_x[:, None] * dy[:-1]
    energy[1][:-1, :] = (((ez[1:, :] - ez[:-1, :]) / dx[:-1, None]) ** 2
                         * dx[:-1, None] * round_y[None, :])
    stored = (energy[0].sum() + energy[1].sum()) * float(z[k1] - z[k0])
    i, j, k = np.unravel_index(loss.cell, grid.shape)
    lost = 0.0
    for c in (0, 1):
        pick = (loss.comp == c) & (k >= k0) & (k < k1)
        lost += float(np.sum(loss.sigma[pick] * energy[c][i[pick], j[pick]] * dz[k[pick]]))
    return math.sqrt(k2[0]) * C0 * cpml.MU_0 * stored / lost


P01 = 2.404825557695773            # the first zero of the Bessel function J0


def _stepped_wall(a: int, b: int, depth: int = 400) -> float:
    """What the steps of a straight wall with its normal along ``(a, b)`` lose over the wall
    itself, from the static potential on the points of a square lattice in front of it: a strip
    ``b`` points wide that repeats along the wall, the far field's gradient at its far end."""
    low = [math.ceil(-a * i / b) for i in range(b)]
    index = {(i, j): n for n, (i, j) in enumerate(
        (i, j) for i in range(b) for j in range(low[i], low[i] + depth))}

    def fold(i, j):                     # the lattice repeats under (b, -a)
        return (i - b, j + a) if i >= b else (i + b, j - a) if i < 0 else (i, j)

    m, rhs = np.zeros((len(index),) * 2), np.zeros(len(index))
    for (i, j), me in index.items():
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            other = fold(i + di, j + dj)
            if other in index:
                m[me, me] += 1.0
                m[me, index[other]] -= 1.0
            elif other[1] < low[other[0]]:
                m[me, me] += 1.0        # a point behind the wall, at zero
            else:
                rhs[me] += (a * di + b * dj) / math.hypot(a, b)
    f = np.linalg.solve(m, rhs)
    lost = 0.0
    for (i, j), me in index.items():
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            other = fold(i + di, j + dj)
            if other not in index and other[1] < low[other[0]]:
                lost += f[me] ** 2
    return lost / math.hypot(a, b)


def test_what_the_steps_of_a_straight_wall_lose():
    pytest.importorskip("tidy3d")
    from openem.scene import surface
    assert surface.steps_loss(1, 0) == 1.0
    assert surface.steps_loss(1, 1) == pytest.approx(1 / math.sqrt(2), rel=1e-12)
    assert surface.steps_loss(2, 1) == pytest.approx(4 / math.sqrt(5) - 1, rel=1e-12)
    assert surface.steps_loss(-1, 2) == surface.steps_loss(2, 1) == surface.steps_loss(1, 2)
    # the same from the potential on the lattice points themselves
    for a, b in ((3, 1), (5, 2), (4, 3)):
        assert surface.steps_loss(a, b) == pytest.approx(_stepped_wall(a, b, 60 * a), rel=1e-9)
    # between the slopes it is worked out for it is read off straight lines
    for a, b in ((40, 1), (17, 1), (9, 1), (11, 4), (13, 9), (25, 24)):
        n = np.array([a, b]) / math.hypot(a, b)
        assert surface._steps_across(n[:1], n[1:])[0] == pytest.approx(surface.steps_loss(a, b),
                                                                       rel=2e-3)
        assert surface._steps_across(n[1:], n[:1])[0] == surface._steps_across(n[:1], n[1:])[0]
    # the old estimate, the cubes of the two components, is 4 % off at 14 degrees
    assert surface.steps_loss(4, 1) == pytest.approx(0.958 * (4 ** 3 + 1) / 17 ** 1.5, rel=1e-3)


def test_the_steps_of_a_round_wall_lose_what_the_wall_does():
    """The TM010 mode of a round cavity, whose H runs around the axis: with the walls of the
    cylinder known the table gives the Q of the closed form; without them the steps lose 17 %
    too little, which the two ends of the cavity dilute to 8 % of the Q."""
    pytest.importorskip("tidy3d")
    from openem.scene import surface
    radius, height, value = 12e-3, 10e-3, 0.6
    closed = ETA0 * P01 / (2 * value * (1 + radius / height))
    wall = [(2, np.zeros(3), radius, 0.0, height)]
    for n in (30, 40):
        grid, pec, masks, k0, k1 = _round_cavity(n, radius, height)
        rs = {key: np.full(v.size, value) for key, v in pec.items()}
        plain = surface.magnetic_conductivity(grid, pec, rs)
        known = surface.magnetic_conductivity(grid, pec, rs, wall)
        q = _q_of_the_tm010_mode(grid, masks, known, k0, k1)
        assert abs(q / closed - 1) < 0.006, (n, q / closed - 1)
        q = _q_of_the_tm010_mode(grid, masks, plain, k0, k1)
        assert 0.06 < q / closed - 1 < 0.10, (n, q / closed - 1)
        if n == 30:
            # the rule edge by edge, which knows no walls of the domain: away from them
            def inner(table):
                return {key: v for key, v in table.items()
                        if all(key[1 + a] < grid.shape[a] - 1 for a in range(3))}
            _same(inner(_as_dict(plain, grid.shape)), inner(_by_hand(grid, pec, rs)))

    # entry by entry: the same cells, and the terms of the round wall over the surplus of the
    # steps in the direction of the wall there
    x, z = np.asarray(grid.axes[0].edges), np.asarray(grid.axes[2].edges)
    xm = 0.5 * (x[1:] + x[:-1])
    before, after = _as_dict(plain, grid.shape), _as_dict(known, grid.shape)
    assert set(before) == set(after)
    middle = (k0 + k1) // 2
    seen = {0: 0, 2: 0}
    for (c, i, j, k), old in before.items():
        if k != middle or c == 1:
            continue
        px, py = (x[i], xm[j]) if c == 0 else (xm[i], xm[j])
        n1, n2 = abs(px) / math.hypot(px, py), abs(py) / math.hypot(px, py)
        surplus = n1 + n2 if c == 2 else surface._steps_across(np.array(n1), np.array(n2))
        assert after[(c, i, j, k)] == pytest.approx(old / surplus, rel=1e-9), (c, i, j, k)
        seen[c] += 1
    assert min(seen.values()) > 50
    # beside an end of the cavity and away from the round wall nothing changes
    centre = int(np.argmin(np.abs(x)))
    for key in ((0, centre + 3, centre + 2, k0), (1, centre + 3, centre + 2, k1 - 1)):
        assert after[key] == before[key] == pytest.approx(value / (z[k0 + 1] - z[k0]))

    # along another axis, and a wall that is not there
    small = [(2, np.zeros(3), 0.5 * radius, 0.0, height)]
    assert surface.magnetic_conductivity(grid, pec, rs, small).sigma == pytest.approx(plain.sigma)
    lying = [(0, np.zeros(3), radius, -1.0, 1.0)]
    assert surface.magnetic_conductivity(grid, pec, rs, lying).sigma != pytest.approx(plain.sigma)


def test_the_decrement_per_step_is_the_time_centred_one():
    loss = SurfaceLoss(comp=np.array([0]), cell=np.array([5]), sigma=np.array([400.0]))
    dt = 1e-12
    a = 400.0 * dt / (2 * cpml.MU_0)
    assert loss.factors(dt)[0] == pytest.approx(1.0 - (1.0 - a) / (1.0 + a), rel=1e-12)


def test_a_stiff_face_is_stepped_after_the_curl():
    """The decrement before the curl leaves the curl as it is, which is a permeability lower
    by ``1 / (1 + a)``: nothing for a metal, too fast for the time step once ``a`` is above
    two per cent. Then the whole table takes the step that divides the curl too."""
    from openem import model
    dt = 1e-12
    metal = SurfaceLoss(comp=np.array([0]), cell=np.array([5]), sigma=np.array([400.0]))
    assert 400.0 * dt / (2 * cpml.MU_0) < 1e-3 and not metal.after_curl(dt)
    limit = model.FACE_STIFF * 2 * cpml.MU_0 / dt
    assert not dataclasses.replace(metal, sigma=np.array([0.999 * limit])).after_curl(dt)
    assert dataclasses.replace(metal, sigma=np.array([1.001 * limit])).after_curl(dt)
    # one stiff face takes the table with it, and the step has no terms
    film = SurfaceLoss(comp=np.array([0, 1]), cell=np.array([5, 9]), sigma=np.array([400.0, 2e6]))
    assert film.after_curl(dt) and not film.wide
    am1, b, scale, total = film.h_terms(dt)
    assert am1.size == b.size == 0 and total == 1.0
    np.testing.assert_allclose(scale, film.sigma * dt / (2 * cpml.MU_0), rtol=1e-12)
    assert scale[1] > 0.5
    # H' = H* - g (H* + H) / (1 + g) with H* = H + add: the update centred in time
    before, add = 0.7, -0.2
    for g in scale:
        after = (before + add) - g * (2 * before + add) / (1 + g)
        assert after == pytest.approx(((1 - g) * before + add) / (1 + g), rel=1e-12)
    # a table without faces has nothing to step
    none = SurfaceLoss(comp=np.zeros(0, np.int32), cell=np.zeros(0, np.int64), sigma=np.zeros(0))
    assert not none.after_curl(dt)


# ------------------------------------------------------------ 2. the physics

DL = 5e-4
GAP = (3, 9)                            # the grid lines along z of the two plates


def _plates(rs: float, steps: int = 1800, n_pml: int = 12, seed: int | None = None) -> Scene:
    """Two plates across z, six cells apart, in a line along x that ends in absorbers and
    repeats along y; a dipole between them and two planes, 80 cells apart, that measure the
    power on its way to the far end. ``rs`` is the surface resistance of the plates; with
    ``seed`` the cells along x are uneven."""
    from openem.scene import surface
    shape = (170, 2, 12)
    kinds = ("PML", "Periodic", "PECBoundary")
    edges = [np.arange(n + 1) * DL for n in shape]
    if seed is not None:
        edges[0] = _uneven(shape[0], seed, DL)
    grid = _grid(edges, kinds)
    dmin = min(float(np.diff(e).min()) for e in edges)
    dt = 0.9 * dmin / (C0 * math.sqrt(3.0))
    params = cpml.PMLParams(num_layers=n_pml)
    pml = {(0, s): cpml.build(params, float(np.diff(edges[0])[0 if s == "lo" else -1]), s, dt)
           for s in ("lo", "hi")}
    cells = [(i, j, k) for i in range(shape[0]) for j in range(shape[1]) for k in GAP]
    pec = {"ex": _flat(shape, cells), "ey": _flat(shape, cells), "ez": _none()}
    loss = None
    if rs:
        loss = surface.magnetic_conductivity(grid, pec, {k: np.full(v.size, rs)
                                                         for k, v in pec.items()})
    f0 = 1.0e10
    wf = _wave(steps, dt, f0, 3e9)
    dip = PointDipole(component=2, indices=np.array([[30, 0, 5], [30, 1, 5]]),
                      coef=np.array([1.0, 1.0]) / DL ** 3, waveform=wf, magnetic=False)
    freqs = np.array([0.8, 1.0, 1.2]) * f0
    planes = [FluxMonitor(name=name, axis=0, plane_index=i, normal_dir=1, freqs=freqs,
                          source_spectrum=np.ones(3, np.complex128))
              for name, i in (("near", 60), ("far", 140))]
    eps = np.ones(shape)
    return Scene(grid=grid, dt=dt, num_time_steps=steps, shutoff=0.0, eps_ex=eps.copy(),
                 eps_ey=eps.copy(), eps_ez=eps.copy(), pml=pml, dipoles=[dip],
                 pec_ex=pec["ex"], pec_ey=pec["ey"], pec_ez=pec["ez"], surface_loss=loss,
                 flux_monitors=planes)


def _through(sc: Scene, res) -> np.ndarray:
    """The part of the power at the near plane that arrives at the far plane, per frequency."""
    near, far = (flux_mod.plane_flux(res.phasors[name].data, sc.grid, axis=0)
                 for name in ("near", "far"))
    assert np.all(near > 0)
    return far / near


def test_a_wave_between_two_lossy_plates_decays_as_the_closed_form_says():
    """A wave between parallel plates with the surface resistance Rs loses ``Rs |H|^2 / 2`` per
    unit area on each plate and carries ``eta0 |H|^2 d / 2`` per unit width, so its power falls
    as ``exp(-2 alpha x)`` with ``alpha = Rs / (eta0 d)``, whatever the frequency."""
    pytest.importorskip("tidy3d")
    rs = 2.0
    sc = _plates(rs)
    lossy = _through(sc, cpu_solver.run(sc, use_shutoff=False, verbose=False))
    ideal = dataclasses.replace(sc, surface_loss=None)
    plain = _through(ideal, cpu_solver.run(ideal, use_shutoff=False, verbose=False))
    np.testing.assert_allclose(plain, 1.0, atol=5e-3)            # perfect plates: no loss
    length = float(sc.grid.x.edges[140] - sc.grid.x.edges[60])
    alpha = -np.log(lossy / plain) / (2 * length)
    want = rs / (ETA0 * (GAP[1] - GAP[0]) * DL)
    assert 2 * want * length > 0.1                               # a decay large enough to see
    np.testing.assert_allclose(alpha, want, rtol=0.02)


def _decay(sc: Scene) -> np.ndarray:
    """Attenuation between the two planes of the plates, per frequency [Np/m]."""
    lossy = _through(sc, cpu_solver.run(sc, use_shutoff=False, verbose=False))
    ideal = dataclasses.replace(sc, surface_loss=None)
    plain = _through(ideal, cpu_solver.run(ideal, use_shutoff=False, verbose=False))
    length = float(sc.grid.x.edges[140] - sc.grid.x.edges[60])
    return -np.log(lossy / plain) / (2 * length)


def _film_decay(rs: float) -> np.ndarray:
    """What the wave between two plates of any surface resistance loses [Np/m]: its field
    across the gap ``d`` is no longer flat, ``kt tan(kt d / 2) = j k0 Rs / eta0``, and along
    the plates it goes as ``sqrt(k0^2 - kt^2)``."""
    d = (GAP[1] - GAP[0]) * DL
    k0 = 2 * np.pi * np.array([0.8, 1.0, 1.2]) * 1.0e10 / C0
    kt = np.sqrt(2j * k0 * rs / (ETA0 * d))                      # the small-angle start
    for _ in range(50):                                          # Newton on kt tan(kt d / 2)
        t = np.tan(0.5 * kt * d)
        kt -= (kt * t - 1j * k0 * rs / ETA0) / (t + 0.5 * kt * d * (1 + t * t))
    return np.abs(np.sqrt(k0 ** 2 - kt ** 2).imag)


def test_plates_of_a_film_decay_as_the_closed_form_says(monkeypatch):
    """Faces stiff enough to be stepped after the curl: plates of 60 ohm per square, where the
    power falls to a hundredth between the planes, and plates of 20 ohm per square both ways."""
    pytest.importorskip("tidy3d")
    from openem import model
    film = _plates(60.0)
    assert film.surface_loss.after_curl(film.dt)
    want = _film_decay(60.0)
    assert 3.5 < 2 * want[1] * 0.04 < 5.0
    np.testing.assert_allclose(_decay(film), want, rtol=0.002)
    # 20 ohm per square is below the threshold. The decrement leaves the curl without its part
    # of the loss, which comes out too small by about the loss of half a time step; after the
    # curl it is right.
    sc = _plates(20.0)
    a = float(sc.surface_loss.sigma.max()) * sc.dt / (2 * cpml.MU_0)
    assert 0.01 < a < model.FACE_STIFF and not sc.surface_loss.after_curl(sc.dt)
    want = _film_decay(20.0)
    short = 1.0 - _decay(sc) / want
    assert np.all(short > 0.5 * a) and np.all(short < a)
    monkeypatch.setattr(model, "FACE_STIFF", 0.0)
    assert sc.surface_loss.after_curl(sc.dt)
    np.testing.assert_allclose(_decay(sc), want, rtol=0.003)


# ------------------------------------------------------------ 3. two solvers, one file

def test_same_answer_as_the_gpu_solver():
    """Both solvers on the plates with uneven cells: the fields at the end of the run and the
    power through the two planes."""
    pytest.importorskip("tidy3d")
    pytest.importorskip("cupy")
    from openem import solver
    from openem.device import Kernels
    sc = _plates(2.0, steps=700, seed=7)
    gpu = solver.run(sc, num_steps=700, use_shutoff=False, kernels=Kernels(), verbose=False,
                     return_fields=True)
    cpu = cpu_solver.run(sc, num_steps=700, use_shutoff=False, verbose=False, return_fields=True)
    for name in ("Ez", "Hy"):
        a, b = np.asarray(gpu.fields[name]), np.asarray(cpu.fields[name])
        assert np.linalg.norm(a) > 0
        assert np.linalg.norm(a - b) < 1e-4 * np.linalg.norm(a), name
    for name in ("near", "far"):
        a, b = gpu.phasors[name].data, cpu.phasors[name].data
        assert np.linalg.norm(a - b) < 1e-4 * np.linalg.norm(a), name
    # and the loss is in the GPU run: without it the fields differ by far more than rounding
    ideal = dataclasses.replace(sc, surface_loss=None)
    plain = solver.run(ideal, num_steps=700, use_shutoff=False, kernels=Kernels(), verbose=False,
                       return_fields=True)
    a, b = np.asarray(gpu.fields["Hy"]), np.asarray(plain.fields["Hy"])
    assert np.linalg.norm(a - b) > 1e-2 * np.linalg.norm(b)
    # plates of a film, whose faces are stepped after the curl
    film = _plates(60.0, steps=700, seed=7)
    assert film.surface_loss.after_curl(film.dt)
    gpu = solver.run(film, num_steps=700, use_shutoff=False, kernels=Kernels(), verbose=False,
                     return_fields=True)
    cpu = cpu_solver.run(film, num_steps=700, use_shutoff=False, verbose=False,
                         return_fields=True)
    for name in ("Ez", "Hy"):
        a, b = np.asarray(gpu.fields[name]), np.asarray(cpu.fields[name])
        assert np.linalg.norm(a) > 0
        assert np.linalg.norm(a - b) < 1e-4 * np.linalg.norm(a), name
    for name in ("near", "far"):
        a, b = gpu.phasors[name].data, cpu.phasors[name].data
        assert np.linalg.norm(a - b) < 1e-4 * np.linalg.norm(a), name


def test_the_table_survives_the_scene_file(tmp_path):
    pytest.importorskip("tidy3d")
    sc = _plates(2.0, steps=10)
    back = serialize.load(serialize.save(sc, tmp_path / "scene.npz"))
    assert back.any_surface_loss
    for name in ("comp", "cell", "sigma"):
        np.testing.assert_array_equal(getattr(back.surface_loss, name),
                                      getattr(sc.surface_loss, name))
    ideal = dataclasses.replace(sc, surface_loss=None)
    assert serialize.load(serialize.save(ideal, tmp_path / "ideal.npz")).surface_loss is None


# ------------------------------------------------------------ 4. from a simulation

MM = 1e3                                # micrometres in a millimetre


def _strips_sim(low_medium, high_medium):
    """Two strips without thickness, one above the other and to its side, over a ground plane
    that is a perfect conductor, as a ``td.Simulation``."""
    import tidy3d as td

    def sheet(z, y, width, medium):
        return td.Structure(geometry=td.Box(center=(0, y * MM, z * MM),
                                            size=(20 * MM, width * MM, 0)), medium=medium)

    return td.Simulation(
        size=(12 * MM, 12 * MM, 6 * MM), center=(0, 0, 1.5 * MM),
        grid_spec=td.GridSpec.uniform(dl=0.5 * MM),
        structures=[sheet(0.0, 0, 12, td.PECMedium()), sheet(1.0, 0, 3, low_medium),
                    sheet(2.0, 4, 2, high_medium)],
        sources=[td.PointDipole(center=(0, 0, 0.5 * MM), polarization="Ez",
                                source_time=td.GaussianPulse(freq0=5e9, fwidth=2e9))],
        monitors=[td.FieldMonitor(center=(0, 0, 0.5 * MM), size=(td.inf, td.inf, 0),
                                  freqs=[5e9], name="f")],
        run_time=2e-10, boundary_spec=td.BoundarySpec.all_sides(td.PML()))


def test_a_lossy_metal_is_a_perfect_conductor_with_a_loss_on_its_faces(monkeypatch):
    td = pytest.importorskip("tidy3d")
    from openem.scene import from_simulation, surface
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    copper = td.LossyMetalMedium(conductivity=58.0, frequency_range=(4e9, 6e9))
    brass = td.LossyMetalMedium(conductivity=15.0, frequency_range=(4e9, 6e9))
    assert surface.surface_resistance(copper) == pytest.approx(
        math.sqrt(math.pi * 5e9 * cpml.MU_0 / 5.8e7), rel=1e-6)
    assert surface.surface_resistance(brass) == pytest.approx(
        math.sqrt(math.pi * 5e9 * cpml.MU_0 / 1.5e7), rel=1e-6)

    ideal = from_simulation(_strips_sim(td.PECMedium(), td.PECMedium()))
    lossy = from_simulation(_strips_sim(copper, brass))
    assert ideal.surface_loss is None and lossy.any_surface_loss
    for name in ("pec_ex", "pec_ey", "pec_ez", "eps_ex", "eps_ey", "eps_ez"):
        np.testing.assert_array_equal(getattr(lossy, name), getattr(ideal, name))
    assert lossy.pec_ex.size > 0
    assert not lossy.any_loss                       # their conductivity is in no cell

    # each strip has its own loss, in the cells that touch it; the ground has none
    loss, shape = lossy.surface_loss, lossy.shape
    k = np.unravel_index(loss.cell, shape)[2]
    z = lossy.grid.z.edges
    dz = np.diff(z)
    k_low = int(np.argmin(np.abs(z - z[np.argmin(np.abs(z))] - 1.0e-3)))
    assert set(np.unique(k)) == {k_low - 1, k_low, k_low + 1, k_low + 2}
    for level, medium in ((k_low - 1, copper), (k_low, copper), (k_low + 1, brass),
                          (k_low + 2, brass)):
        pick = (loss.comp < 2) & (k == level)       # Hx and Hy below and above the strip
        assert pick.any()
        np.testing.assert_allclose(loss.sigma[pick],
                                   surface.surface_resistance(medium) / dz[level], rtol=1e-6)


def test_the_round_walls_of_a_simulation_and_a_round_cavity_from_a_description(monkeypatch):
    td = pytest.importorskip("tidy3d")
    from openem import spec as sp
    from openem.scene import from_simulation, surface
    from validation import conductors
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")

    rod = td.Cylinder(center=(1, 2, 3), radius=0.5, length=4, axis=0)
    cone = td.Cylinder(center=(0, 0, 0), radius=1, length=2, axis=2, sidewall_angle=0.1)
    hole = td.Cylinder(center=(0, 0, 0), radius=0.2, length=td.inf, axis=1)
    slab = td.Box(center=(0, 0, 0), size=(4, 4, 1))
    metal = td.LossyMetalMedium(conductivity=58.0, frequency_range=(4e9, 6e9))
    sim = td.Simulation(
        size=(8, 8, 8), run_time=1e-12, grid_spec=td.GridSpec.uniform(dl=0.5),
        structures=[td.Structure(geometry=td.GeometryGroup(geometries=[rod, slab]), medium=metal),
                    td.Structure(geometry=cone, medium=metal),
                    td.Structure(geometry=td.ClipOperation(operation="difference",
                                                           geometry_a=slab, geometry_b=hole),
                                 medium=td.Medium(permittivity=2.0))])
    walls = surface.round_walls(sim)
    assert [(w[0], w[2]) for w in walls] == [(0, pytest.approx(0.5e-6)), (1, pytest.approx(0.2e-6))]
    np.testing.assert_allclose(walls[0][1], [1e-6, 2e-6, 3e-6])
    assert (walls[0][3], walls[0][4]) == pytest.approx((-1e-6, 3e-6))
    assert walls[1][3] == -np.inf and walls[1][4] == np.inf

    # the cylindrical cavity of the validation, from its description to the table of the scene
    description = conductors.round_cavity(1e5)
    built = sp.build(description)
    sc = from_simulation(built.sim)
    z = sc.grid.z.edges
    k0, k1 = (int(np.argmin(np.abs(z - s * 5e-3))) for s in (-1, 1))
    masks = {}
    for key in KEYS:
        masks[key] = np.zeros(sc.shape, dtype=bool)
        masks[key].ravel()[getattr(sc, "pec_" + key)] = True
    band = description["frequency"]
    rs = float(conductors.surface_resistance(1e5, 0.5e9 * (band["min"] + band["max"])))
    q = _q_of_the_tm010_mode(sc.grid, masks, sc.surface_loss, k0, k1)
    assert abs(q / conductors.round_cavity_q(12e-3, 10e-3, rs) - 1) < 0.006


def test_a_description_with_a_real_metal():
    td = pytest.importorskip("tidy3d")
    from openem import spec as sp

    def line(metal, band=(4, 6)):
        """A microstrip line whose strip and ground are of ``metal``: properties, or "pec"."""
        name = metal if isinstance(metal, str) else "metal"
        materials = {"board": {"permittivity": 4.4}}
        if name == "metal":
            materials["metal"] = metal
        return {
            "unit": "mm", "frequency": {"min": band[0], "max": band[1], "unit": "GHz"},
            "materials": materials,
            "objects": [
                {"name": "board", "shape": "box", "material": "board",
                 "center": [0, 0, 0.8], "size": [30, 20, 1.6]},
                {"name": "ground", "shape": "box", "material": name,
                 "center": [0, 0, 0], "size": [30, 20, 0]},
                {"name": "strip", "shape": "box", "material": name,
                 "center": [0, 0, 1.6], "size": [30, 3, 0]}],
            "ports": [{"name": "p1", "center": [-12, 0, 0.8], "size": [3, 0, 1.6],
                       "voltage_axis": "z", "impedance": 50}],
        }

    built = sp.build(line({"conductivity": 5.8e7}))
    media_of = {s.name: s.medium for s in built.sim.structures}
    assert type(media_of["strip"]) is td.LossyMetalMedium
    assert media_of["strip"].conductivity == pytest.approx(58.0)
    assert tuple(media_of["strip"].frequency_range) == pytest.approx((4e9, 6e9))
    told = [t for t in built.notes if "surface resistance" in t]
    assert len(told) == 1 and "18.4 milliohm" in told[0] and "5 GHz" in told[0]
    assert not [t for t in built.warnings if "surface resistance" in t]
    # the strip and the ground are sheets without the thickness of a foil (tests/test_rim_loss.py)
    assert len([t for t in built.warnings if "rim of a sheet" in t]) == 1

    block = line({"conductivity": 5.8e7})
    block["objects"][1].update(center=[0, 0, -0.5], size=[30, 20, 1.0])
    block["objects"][2].update(center=[0, 0, 1.7], size=[30, 3, 0.2])
    blocks = sp.build(block)
    assert len([t for t in blocks.notes if "surface resistance" in t]) == 1
    assert not [t for t in blocks.warnings if "rim of a sheet" in t]

    wide = sp.build(line({"conductivity": 5.8e7}, band=(1, 9)))
    warned = [t for t in wide.warnings if "surface resistance" in t]
    assert len(warned) == 1 and "8.25 milliohm at 1 GHz" in warned[0]
    assert "24.8 milliohm at 9 GHz" in warned[0]

    ideal = sp.build(line("pec"))
    assert all(type(s.medium) is not td.LossyMetalMedium for s in ideal.sim.structures)
    assert not [t for t in ideal.notes + ideal.warnings if "surface resistance" in t]
    block = {"unit": "mm", "frequency": {"min": 4, "max": 6, "unit": "GHz"},
             "objects": [{"name": "block", "shape": "box", "center": [0, 0, 1], "size": [10, 10, 2],
                          "material": {"permittivity": 1.0, "conductivity": 5.0}}],
             "sources": [{"type": "dipole", "center": [0, 0, 6], "polarization": "z"}]}
    poor = sp.build(block)
    assert type(poor.sim.structures[0].medium) is td.Medium            # below a metal: a volume
