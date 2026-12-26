# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""How far a conducting sheet that ends on a grid line acts beyond that line.

    python -m validation.edge_reach                 # the table and the fit
    python -m validation.edge_reach --out reach.json

At low frequency the fields of the scheme around a strip follow the node potentials of the
grid: the five-point Laplace equation on the rectilinear grid, with the nodes of the sheet held
at the potential of the strip. This script solves that equation for a strip over a ground plane
and reads the reach of an edge off the capacitance: the capacitance on the grid is that of a
strip that is wider than its nodes by twice the reach.

The reference is the same solver on square cells of two sizes, extrapolated to cells of no size
(the error of the edge is first order in the cell), so that the walls of the box and the rest
of the discretisation cancel. For a strip in air it agrees with the closed form of Hammerstad
and Jensen within 0.2 %.

Result (:func:`openem.mesh.edge_reach`): the reach is ``0.25 (a^p + n^p)^(1/p)`` with
``p = 9/4`` for a cell of length ``a`` across the edge and cells of thickness ``n`` normal to the
sheet. Where the cells below and above the sheet differ, ``n`` is their mean with the power
``p``, weighted with the permittivities on the two sides (:func:`openem.mesh.normal_cell`). The
law holds within 7 % for ``n / a`` from 1/5 to 16, cells above the sheet from half to three
times as thick as those below, and substrate permittivities from 1 to 10. A square cell gives a
third of its side, the one-third rule of time-domain meshing; a cell that is far from square
gives a quarter of its longer side. Needs scipy.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from openem import mesh
from validation import lines

EPS0 = 8.8541878128e-12
C0 = 299792458.0
FAR = 60.0                 # distance of the walls, in substrate thicknesses
UNIFORM = 10               # equal cells on either side of the edge and of the sheet


def _outwards(start: float, first: float, end: float, largest: float, ratio: float = 1.15) -> list:
    """Nodes beyond ``start`` up to ``end``: the cells grow from ``first`` by ``ratio`` each."""
    out, x, d = [], start, first
    while x < end:
        d = min(d * ratio, largest)
        x += d
        out.append(x)
    return out


def _axes(half_width: float, across: float, below: int, above: float, h: float = 1.0):
    """The nodes of the cross section, with the symmetry plane of the strip at x = 0.

    Returns ``(x, z, index of the last node of the strip, index of the plane of the strip)``.
    """
    inner = [half_width]
    while len(inner) <= UNIFORM and inner[-1] - across > -1e-12:
        inner.append(inner[-1] - across)
    left = inner[-1]
    rest = []
    if left > 1e-9:
        n = max(1, int(np.ceil(left / min(max(across, h / 8), left))))
        rest = [left * k / n for k in range(n)]
    else:
        inner[-1] = 0.0
    x = sorted(set(np.round(rest + inner, 12)))
    last = len(x) - 1
    x += [half_width + k * across for k in range(1, UNIFORM + 1)]
    x += _outwards(x[-1], across, half_width + FAR * h, h)
    dz = h / below
    z = [k * dz for k in range(below + 1)]
    z += [h + k * above * dz for k in range(1, UNIFORM + 1)]
    z += _outwards(z[-1], above * dz, FAR * h, h)
    return np.array(x), np.array(z), last, below


def capacitance(half_width: float, across: float, below: int, above: float = 1.0,
                permittivity: float = 1.0) -> float:
    """Capacitance per length (F/m) of a strip whose nodes reach to ``half_width`` on either
    side, over a ground plane at distance 1.

    Args:
        across: Length of the cells around the edge, across it.
        below: Number of cells between the ground plane and the strip.
        above: Thickness of the cells above the strip, as a multiple of those below.
        permittivity: Relative permittivity between the ground plane and the strip.
    """
    import scipy.sparse as sparse
    from scipy.sparse.linalg import spsolve

    x, z, last, plane = _axes(half_width, across, below, above)
    nx, nz = x.size, z.size
    dx, dz = np.diff(x), np.diff(z)
    eps = np.ones((nx - 1, nz - 1))
    eps[:, :plane] = permittivity
    node = np.arange(nx * nz).reshape(nx, nz)
    rows, cols, vals = [], [], []
    diagonal = np.zeros(nx * nz)

    def link(a, b, g):
        a, b, g = a.ravel(), b.ravel(), g.ravel()
        rows.extend([a, b])
        cols.extend([b, a])
        vals.extend([-g, -g])
        np.add.at(diagonal, a, g)
        np.add.at(diagonal, b, g)

    # an edge of the grid carries the flux through half of the two cells beside it
    face = np.zeros((nx - 1, nz))
    face[:, 1:] += 0.5 * eps * dz
    face[:, :-1] += 0.5 * eps * dz
    link(node[:-1], node[1:], face / dx[:, None])
    face = np.zeros((nx, nz - 1))
    face[1:] += 0.5 * eps * dx[:, None]
    face[:-1] += 0.5 * eps * dx[:, None]
    link(node[:, :-1], node[:, 1:], face / dz)
    matrix = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(nx * nz, nx * nz)) + sparse.diags(diagonal)
    held = np.zeros((nx, nz), bool)
    held[:, 0] = held[-1, :] = held[:, -1] = True          # ground plane and the two far walls
    held[: last + 1, plane] = True
    potential = np.zeros((nx, nz))
    potential[: last + 1, plane] = 1.0
    held, potential = held.ravel(), potential.ravel()
    free = ~held
    potential[free] = spsolve(matrix[free][:, free].tocsc(), -(matrix[free][:, held] @ potential[held]))
    return 2.0 * EPS0 * float(potential @ (matrix @ potential))


def reference(width: float, permittivity: float = 1.0, fine: int = 32) -> tuple[float, float]:
    """Capacitance of a strip of true ``width`` and its change with the width."""
    def exact(w):
        return (2 * capacitance(w / 2, 0.5 / fine, 2 * fine, permittivity=permittivity)
                - capacitance(w / 2, 1.0 / fine, fine, permittivity=permittivity))

    step = 0.25
    return exact(width), (exact(width + step) - exact(width - step)) / (2 * step)


#: (cells between ground plane and strip, cell across the edge, cells above against below)
CASES = [(2, 1 / 16, 1.0), (4, 1 / 16, 1.0), (6, 1 / 15, 1.0), (8, 1 / 16, 1.0), (12, 1 / 12, 1.0),
         (16, 1 / 16, 1.0), (32, 1 / 32, 1.0), (16, 1 / 12, 1.0), (16, 1 / 8, 1.0), (16, 1 / 6, 1.0),
         (16, 1 / 4, 1.0), (16, 1 / 3, 1.0), (8, 1 / 8, 1.4), (8, 1 / 8, 2.0), (8, 1 / 8, 3.0),
         (8, 1 / 8, 0.5), (4, 1 / 16, 1.4), (4, 1 / 16, 2.0), (4, 1 / 16, 0.5), (3, 1 / 6, 1.4),
         (3, 1 / 12, 1.4), (6, 1 / 15, 1.4), (6, 1 / 6, 1.4), (6, 1 / 6, 2.0), (12, 1 / 12, 1.4),
         (12, 1 / 6, 1.4), (16, 1 / 16, 0.5), (16, 1 / 8, 2.0), (4, 1 / 4, 1.4)]


def study(width: float = 2.0, permittivities=(1.0, 2.2, 4.4, 9.8)) -> dict:
    """The reach of an edge for the cells of :data:`CASES`, against the law of the mesh
    generator."""
    rows = []
    for permittivity in permittivities:
        exact, slope = reference(width, permittivity)
        for below, across, above in CASES:
            normal = mesh.normal_cell(1.0 / below, above / below, permittivity, 1.0)
            reach = (capacitance(width / 2, across, below, above, permittivity) - exact) / (2 * slope)
            rows.append({"permittivity": permittivity, "across": across, "normal": normal,
                         "above_over_below": above, "reach": float(reach),
                         "law": mesh.edge_reach(across, normal)})
    air = 1.0 / (C0 * lines.hammerstad_jensen(width, 1.0, 1.0)[0])
    return {"width_over_height": width, "rows": rows,
            "reference_against_closed_form": float(reference(width)[0] / air - 1.0),
            "largest_difference_to_law": float(max(abs(r["law"] / r["reach"] - 1) for r in rows))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="write the numbers to this JSON file")
    args = ap.parse_args(argv)
    result = study()
    print(f"reference against Hammerstad-Jensen, strip in air: "
          f"{100 * result['reference_against_closed_form']:+.2f} %")
    print("permittivity  above/below  normal/across  reach/longer side   law    difference")
    for r in result["rows"]:
        longer = max(r["across"], r["normal"])
        print(f"   {r['permittivity']:5.1f}        {r['above_over_below']:4.1f}       "
              f"{r['normal'] / r['across']:7.3f}        {r['reach'] / longer:.4f}        "
              f"{r['law'] / longer:.4f}   {100 * (r['law'] / r['reach'] - 1):+5.1f} %")
    print(f"largest difference to the law: {100 * result['largest_difference_to_law']:.1f} %")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
