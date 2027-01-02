# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Guided modes of a waveguide on the cross-section of a Yee grid.

A mode travels along ``w`` as ``exp(i n k0 w)`` with a profile that keeps its shape. Taking that
derivative out of Maxwell's equations and leaving the Yee differences in the two transverse axes
``u`` and ``v`` gives an eigenvalue problem for the effective index ``n`` (Zhu and Brown, Optics
Express 10, 853, 2002). Its operator is the one the time stepping applies in a plane, so a profile
from here is a mode of the grid and not only of the continuous waveguide.

**Equations.** Lengths are scaled with ``k0`` and ``H`` with the impedance of vacuum, the time
dependence is ``exp(-i w t)``. The four transverse components are the unknowns; the difference
equations around a cell give the other two and the eigenvalue problem,

    i Hw   = du Ev - dv Eu            n Eu = -i du E3 + (c Hv - b Hw)
    -i Dw  = du Hv - dv Hu            n Ev = -i dv E3 - (c Hu - a Hw)
    Ew     = Dw / eps_w               n Hv = -i dv H3 + (c eps_u Eu - a Dw)
    E3     = c Ew + a Eu + b Ev       n Hu = -i du H3 - (c eps_v Ev - b Dw)
    H3     = c Hw + a Hu + b Hv

where ``t = (a, b, c)`` is the direction in which the waveguide continues at a point of the plane,
and ``E3 = t.E``, ``H3 = t.H`` are the components along it. These are Maxwell's equations in the
coordinates ``r = u eu + v ev + s t`` (Ward and Pendry, J. Mod. Opt. 43, 773, 1996), written with
the physical components:

- straight and normal to the plane, ``t = (0, 0, 1)``. The transverse E and H then only appear in
  each other's equations, and what is solved is ``n^2`` of the transverse E, with real numbers when
  nothing absorbs;
- a bend of radius ``R`` in the u-w plane, ``t = (0, 0, 1 + (u - u0) / R)`` with ``u0`` the middle
  of the plane: cylindrical coordinates with the phase counted along the arc through ``u0``;
- a plane at an angle, ``t = (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta))``. The
  products with ``a`` and ``b`` need a component at the place of another one, and take the mean of
  its two neighbours along one axis;
- both at once: the two vectors add up, because a rotation about a centre that does not lie in
  the plane has a constant component along ``u``.

**Perfect conductors.** An edge in a conductor has no field, and the equation for its H carries
the surface current instead. That current takes the place of the field as the unknown, with zero
on the left-hand side of its row, so all other equations hold to rounding, as in the time stepping.

**Absorbing cells** use the stretched coordinate of :mod:`openem.cpml`; in a bend the radius is
continued along the same complex coordinate.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigs, splu

from openem.cpml import C_0, EPSILON_0, ETA_0, PMLParams, profile

__all__ = ["Modes", "overlap", "solve"]

#: Modes whose effective indices differ by less than this count as degenerate.
DEGENERATE = 1e-10
#: Modes looked for beyond those asked for, so that a degenerate pair is not cut in two.
EXTRA = 2
#: The stretched cells of an absorber have modes of their own, with an index that can lie anywhere
#: near those of the waveguide. A mode with more than this share of its ``|E|^2`` there is left out.
ABSORBED = 0.25
#: The product of the two operators is made without the part of it that is zero once the rounding of
#: that part, by its largest terms, could reach this much: for cells under about 1/8000 of a wavelength.
ROUNDING = 0.01
#: Relative change of the frequency for the derivative of the operator in the group index.
STEP = 1e-5
#: Below this number of unknowns the full matrix is diagonalized: the iteration needs more
#: unknowns than modes.
DENSE = 100
#: How the sparse factorizations are ordered. For the equations of the transverse E, whose
#: nonzeros are nearly symmetric about the diagonal, the first takes a third of the time; with E
#: and H as unknowns the small diagonal needs the pivoting of the second.
SYMMETRIC = {"permc_spec": "MMD_AT_PLUS_A",
             "options": {"SymmetricMode": True, "DiagPivotThresh": 0.01}}
BY_COLUMNS = {"permc_spec": "COLAMD"}
#: From this number of unknowns on the first is told not to treat neighbouring columns as one (``relax``):
#: joined, a few of them can grow so long that the factorization takes fifteen times as long. The factors
#: have the same size either way, and the indices differ in the last digit.
LARGE = 50_000


@dataclass(frozen=True)
class Modes:
    """Modes of one cross-section at one frequency, highest effective index first.

    ``E`` (V/m) and ``H`` (A/m) have the shape ``(3, nu, nv, num_modes)``: the components along
    u, v, w at their Yee positions in the transverse plane. Along an axis, index ``i`` stands for
    the line ``u[i]`` or for the middle of the cell above it:

        Eu, Hv: middle in u, line in v      Ev, Hu: line in u, middle in v
        Ew: line in both                    Hw: middle in both

    All six belong to one value of w. The half cell between E and H along w is left to the caller,
    and so is what follows from it: in the time stepping, with cells of the size ``dw`` along w,
    the power of these fields is ``cos(n_eff k0 dw / 2)`` W.

    **Normalization.** Each mode carries 1 W through the given part of the plane, absorbing cells
    left out (behind a mirror there is as much again). The phase is such that the largest sample
    of Eu and Ev is real and positive; of several samples of the same size (to 1e-6) it is the
    first one, Eu before Ev.

    **Degenerate modes** (:data:`DEGENERATE`) are combined so that they are orthogonal and the
    share of Eu in them is the largest and the smallest possible, largest first: the two modes of
    a round or square core come out polarized along u and along v.

    ``n_eff`` counts along the direction of travel, so its real part is positive for ``direction``
    "-" as well, and the fields go as ``exp(-i n_eff k0 s)`` there.
    """

    n_eff: np.ndarray
    E: np.ndarray
    H: np.ndarray
    u: np.ndarray
    v: np.ndarray
    freq: float
    direction: str = "+"
    symmetry: tuple = (0, 0)
    pml: tuple = (0, 0)
    angle_theta: float = 0.0
    group_index: np.ndarray | None = None
    upper: tuple = (0, 0)

    @property
    def num_modes(self) -> int:
        return self.n_eff.size

    def te_fraction(self) -> np.ndarray:
        """The share of Eu in the transverse electric field of each mode, by ``|E|^2``."""
        area = _areas(self)
        eu, ev = (np.einsum("ij,ijm->m", area[k], np.abs(self.E[k]) ** 2) for k in (0, 1))
        return eu / (eu + ev)

    def effective_area(self) -> np.ndarray:
        """``(int |E|^2)^2 / int |E|^4`` in m^2 (Agrawal, Nonlinear Fiber Optics, section 2.3), of
        all three components of E, each squared and then brought to the cell centres."""
        sizes = [_sizes(x, n, s)[0] for x, n, s in _axes_of(self)]
        for d, wall in zip(sizes, self.upper):
            d[-1] *= 0.5 if wall else 1.0                # the other half is behind the magnetic wall
        cells = np.outer(*sizes)
        to_u, to_v = (_to_centre(x.size - 1, wall) for x, wall in zip((self.u, self.v), self.upper))
        out = []
        for m in range(self.num_modes):
            eu2, ev2, ew2 = np.abs(self.E[..., m]) ** 2
            intensity = eu2 @ to_v.T + to_u @ (ev2 + ew2 @ to_v.T)
            out.append(np.sum(cells * intensity) ** 2 / np.sum(cells * intensity ** 2))
        return np.array(out)

    def impedance(self, conductors: np.ndarray) -> np.ndarray:
        """The impedance ``2 P / |I|^2`` of every mode in ohm, ``P`` the (complex) power it carries and
        ``I`` the current that runs one way along the conductors and back in the others: the
        characteristic impedance of a line of two conductors. ``conductors`` numbers them from 1
        on the crossings of the grid lines, ``(nu, nv)``, all but the one that reaches the edge of
        the plane, and is 0 elsewhere. As the fields, it goes with ``exp(-i w t)``."""
        around = self._currents()
        currents = np.stack([around[conductors == k].sum(axis=0)
                             for k in np.unique(conductors[conductors > 0])])
        one_way = 0.5 * (np.abs(currents).sum(axis=0) + np.abs(currents.sum(axis=0)))
        area = _areas(self)
        twice = (np.einsum("ij,ijm,ijm->m", area[0], self.E[0], self.H[1].conj())
                 - np.einsum("ij,ijm,ijm->m", area[1], self.E[1], self.H[0].conj()))
        return (twice if self.direction == "+" else -twice) / one_way ** 2

    def wall_loss(self, sigma: np.ndarray, rim: np.ndarray | None = None) -> np.ndarray:
        """The attenuation of every mode, in 1/m, by the surface currents that it drives in walls that
        are good conductors, by perturbation: the power they take per length over twice the power
        that the mode carries (D. M. Pozar, Microwave Engineering, section 2.7),

            alpha = 1/2 int Rs |n x H|^2 dl / (2 P)

        ``sigma`` has the walls as the time stepping has them, as a magnetic conductivity ``Rs / d`` in
        ohm/m of the cells of Hu, Hv and Hw beside a wall, ``(3, nu, nv)``, where d is the size of the
        cell across the wall. ``rim`` ``(nu, nv)`` is what :class:`openem.model.SurfaceLoss` calls
        ``edge_ohm``, of the edges along w. The fields of the mode are those between perfect conductors."""
        (du, lu), (dv, lv) = (_sizes(x, n, s) for x, n, s in _axes_of(self))
        area = np.stack([np.outer(lu, dv), np.outer(du, lv), np.outer(du, dv)])
        lost = np.einsum("cij,cijm->m", area * sigma, np.abs(self.H) ** 2)
        if rim is not None and np.any(rim):
            cells = np.outer(lu, lv)
            ohm = np.divide(rim, cells, out=np.zeros_like(cells), where=cells > 0)
            lost = lost + np.einsum("ij,ijm->m", ohm, np.abs(self._currents()) ** 2)
        whole = _areas(self)
        twice = (np.einsum("ij,ijm,ijm->m", whole[0], self.E[0], self.H[1].conj())
                 - np.einsum("ij,ijm,ijm->m", whole[1], self.E[1], self.H[0].conj())).real
        return 0.5 * lost / np.abs(twice)

    def _currents(self) -> np.ndarray:
        """Ampere's law around each crossing of two grid lines, in A: in a conductor the current along w."""
        (_du, lu), (_dv, lv) = (_sizes(x, n, s) for x, n, s in _axes_of(self))
        return (np.diff(self.H[1], axis=0, prepend=0.0) * lv[None, :, None]
                - np.diff(self.H[0], axis=1, prepend=0.0) * lu[:, None, None])

    def reversed(self) -> "Modes":
        """The same modes travelling the other way: transverse H and Ew change sign. That holds
        for a waveguide normal to the plane; at an angle, call :func:`solve` for the other
        direction."""
        if self.angle_theta:
            raise NotImplementedError("at an angle the modes of the two directions have different "
                                      "profiles: call solve with the other direction")
        flip = np.array([1.0, 1.0, -1.0]).reshape(3, 1, 1, 1)
        return replace(self, E=self.E * flip, H=-self.H * flip,
                       direction="-" if self.direction == "+" else "+")


def overlap(modes: Modes, E: np.ndarray, H: np.ndarray, conjugate: bool = True) -> np.ndarray:
    """The amplitudes of ``modes`` in a field on the same plane.

    ``E`` and ``H`` are ``(3, nu, nv, ...)`` at the Yee positions (only the transverse components
    are read), and the result is ``(num_modes, ...)``. With ``conjugate``,

        a = 1/4 int (Em* x H + E x Hm*) . dS / P,      P = 1/2 Re int (Em x Hm*) . dS = +-1 W

    which is zero for a mode of the other direction and for any other mode of a lossless guide, so
    ``overlap(modes, ...)`` and ``overlap(modes.reversed(), ...)`` split a field into what travels
    forward and what travels backward, and ``|a|^2`` is the power in W. Modes with a loss are
    orthogonal without the conjugate (Snyder and Love, Optical Waveguide Theory, chapter 11):
    ``conjugate=False`` takes the plain products, for waveguides normal to the plane.
    """
    if modes.angle_theta and not conjugate:
        raise NotImplementedError("conjugate=False needs a waveguide normal to the plane")
    area = _areas(modes)
    em, hm = modes.E, modes.H
    if conjugate:
        em, hm = em.conj(), hm.conj()

    def cross(e, h, form):
        return (np.einsum(form, area[0], e[0], h[1]) - np.einsum(form, area[1], e[1], h[0]))

    # Em x H + E x Hm, and the same of the mode with itself
    mixed = cross(em, H, "ij,ijm,ij...->m...") + _swap(cross(E, hm, "ij,ij...,ijm->...m"))
    if conjugate:
        return mixed * (0.25 if modes.direction == "+" else -0.25)
    own = 2.0 * cross(em, hm, "ij,ijm,ijm->m")
    return mixed / own.reshape(-1, *[1] * (mixed.ndim - 1))


def _swap(a: np.ndarray) -> np.ndarray:
    return np.moveaxis(a, -1, 0)


def solve(u, v, eps, freq: float, *, num_modes: int = 1, target_index: float | None = None,
          symmetry: tuple = (0, 0), upper: tuple = (0, 0), pml: tuple = (0, 0),
          bend_radius: float | None = None, bend_axis: int | None = None, angle_theta: float = 0.0,
          angle_phi: float = 0.0, direction: str = "+", pec=None, cut=None, mu=None,
          group_index: bool = False, deps_dfreq=None, dmu_dfreq=None) -> Modes:
    """The modes of a cross-section.

    Args:
        u, v: Grid lines of the two transverse axes in metres, ``nu + 1`` and ``nv + 1`` of them;
            (u, v, w) is right-handed. An axis with a single cell is one along which nothing
            varies (a slab).
        eps: Relative permittivity at the Yee positions of Eu, Ev and Ew, three arrays of the
            shape ``(nu, nv)`` (index ``i``: the middle of cell ``i``, or its lower line). A
            positive imaginary part is a loss.
        freq: Frequency in Hz. For a source plane it is the frequency that the leapfrog in time
            makes of the wanted one, ``sin(pi f dt) / (pi dt)``.
        num_modes: How many modes to return: the propagating ones closest to ``target_index``.
            Below the index of its surroundings an open waveguide has none of its own; those that
            come back there are waves of the box that the walls make.
        target_index: Effective index to search at; by default the highest refractive index of
            the transparent materials in the plane. In a bend, or for a mode bound to a metal, the
            wanted mode may lie elsewhere.
        symmetry: What stands on the first line of each axis: 0 or -1 a perfect electric
            conductor, 1 a perfect magnetic one (a mirror with a tangential E).
        upper: What stands at the upper end of each axis: 0 a perfect electric conductor on the last
            line, 1 a perfect magnetic one in the middle of the last cell, where the solver in time
            has it.
        pml: Number of absorbing cells inside the lines at both ends of each axis, or only at the
            one without a mirror: the upper end where ``symmetry`` is not 0, the lower one where
            ``upper`` is not.
        bend_radius: Radius in metres of the bend through the middle of the plane, positive when
            the centre of curvature lies on the low side.
        bend_axis: The axis (0: u, 1: v) about which the waveguide bends.
        angle_theta, angle_phi: Direction of the waveguide axis, in radians: the angle to w, and
            the azimuth from u towards v. ``n_eff`` counts along the waveguide axis.
        direction: "+" for modes travelling towards +w, "-" towards -w.
        pec: Where E is zero because the edge lies in a perfect conductor: three boolean arrays
            like ``eps``, or None. The permittivity there is not read.
        cut: For conductors whose surfaces do not follow the grid, the parts that lie outside them
            (:mod:`openem.scene.conformal`): ``(edges, faces)`` with three arrays like ``eps``
            each, for the edges of Eu, Ev and Ew and for the faces of Hu, Hv and Hw; 1 where nothing
            is cut. The E returned on a cut edge is the average over the whole of it.
        mu: Relative permeability at the places of Hu, Hv and Hw, three arrays like ``eps``; None
            for that of vacuum. ``target_index`` then starts from the highest ``sqrt(eps mu)``.
        group_index: Also compute ``c / (group velocity)``.
        deps_dfreq: Derivative of ``eps`` with respect to the frequency (1/Hz), three arrays, for
            the group index of dispersive materials.
        dmu_dfreq: The same of ``mu``.

    The group index is the derivative of ``n_eff freq`` on this very grid, from the first-order
    perturbation of the eigenvalue and without another solution; its real part is returned. Without
    ``deps_dfreq`` the materials count as free of dispersion.

    Accuracy: second order in the cell size, provided that surfaces lie on grid lines and the
    samples on them carry the mean permittivity; first order where a surface is staircased, and at
    an angle for modes with E across a slanted surface.
    """
    if direction not in ("+", "-"):
        raise ValueError(f"direction must be '+' or '-', got {direction!r}")
    if num_modes < 1:
        raise ValueError(f"num_modes must be at least 1, got {num_modes}")

    def plane_at(f, permittivity, permeability):
        return _plane(u, v, permittivity, pec, cut, f, symmetry, upper, pml, bend_radius, bend_axis,
                      angle_theta, angle_phi, permeability)

    plane = plane_at(freq, eps, mu)
    target = _highest_index(plane, mu) if target_index is None else float(target_index)
    if not target > 0.0:
        raise ValueError(f"target_index must be positive, got {target_index}")
    sign = 1 if direction == "+" else -1

    n_eff, e, h = _eigenmodes(plane, num_modes, target, sign)
    modes = Modes(n_eff, e, h / ETA_0, plane.u.lines, plane.v.lines, float(freq), direction,
                  tuple(int(s) for s in symmetry), tuple(int(p) for p in pml), float(angle_theta),
                  upper=tuple(int(s) for s in upper))
    modes = _normalized(modes, num_modes)
    if group_index:
        slopes = [np.zeros_like(part) for part in eps] if deps_dfreq is None else deps_dfreq
        if len(slopes) != 3 or any(np.shape(s) != np.shape(e) for s, e in zip(slopes, eps)):
            raise ValueError("deps_dfreq has to be three arrays like eps")

        def moved(parts, slopes, d):
            if parts is None or slopes is None:
                return parts
            return [np.asarray(e) + d * freq * np.asarray(s) for e, s in zip(parts, slopes)]
        low, high = (plane_at(freq * (1.0 + d), moved(eps, slopes, d), moved(mu, dmu_dfreq, d))
                     for d in (-STEP, STEP))
        modes = replace(modes, group_index=_group_index(modes, plane, target, low, high))
    return modes


# ---------------------------------------------------------------------------------- the plane


class _Axis(NamedTuple):
    """One transverse axis: its lines (m), the cells that do not absorb, and the differences and
    means between lines and cell centres as matrices ``(n, n)``, lengths scaled with ``k0``.
    ``at_line`` and ``at_centre`` are the coordinates in metres, complex in absorbing cells, and
    ``d_line``, ``d_centre`` the sizes that belong to them, stretched likewise."""

    lines: np.ndarray
    inner: slice
    forward: sp.csr_matrix
    backward: sp.csr_matrix
    to_centre: sp.csr_matrix
    at_line: np.ndarray
    at_centre: np.ndarray
    d_line: np.ndarray
    d_centre: np.ndarray

    @property
    def n(self) -> int:
        return self.lines.size - 1

    @property
    def absorbs(self) -> bool:
        return self.inner != slice(0, self.n)


class _Plane(NamedTuple):
    """The cross-section: the two axes, the permittivities (flat, 1 in conductors), which E are
    alive, the parts of their edges and of the faces of H outside conductors, and the direction
    ``(a, b, c)`` of the waveguide, with ``c`` as arrays over (u line or centre, v line or centre):
    ``c["lc"]`` is on the lines of u and the centres of v."""

    u: _Axis
    v: _Axis
    eps: tuple
    live: tuple
    edge: tuple
    face: tuple
    k0: float
    a: float
    b: float
    c: dict

    @property
    def tilted(self) -> bool:
        return self.a != 0.0 or self.b != 0.0


def _to_centre(n: int, upper: int = 0) -> sp.csr_matrix:
    """Mean of the two lines of each cell; the last line is a wall and counts as zero, or as the image of
    the one before it where ``upper`` is a magnetic wall between them."""
    if n == 1:
        return sp.identity(1, format="csr")
    return sp.diags([np.append(np.full(n - 1, 0.5), 1.0 if upper else 0.5), np.full(n - 1, 0.5)], [0, 1],
                    format="csr")


def _sizes(lines: np.ndarray, npml: int, walls: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Cell sizes along an axis and the sizes that belong to its lines (half the two cells beside
    each), without the absorbing cells."""
    d = np.diff(lines)
    if npml:
        below, above = walls
        if not above:
            d[-npml:] = 0.0
        if not below:
            d[:npml] = 0.0
    return d, _line_sizes(d)


def _line_sizes(d: np.ndarray) -> np.ndarray:
    if d.size == 1:
        return d.copy()
    return 0.5 * (d + np.concatenate([[0.0], d[:-1]]))


def _axes_of(modes: Modes):
    return zip((modes.u, modes.v), modes.pml, zip(modes.symmetry, modes.upper))


def _areas(modes: Modes) -> np.ndarray:
    """The area that belongs to each sample of (Eu, Ev, Ew), equally of (Hv, Hu); ``(3, nu, nv)``
    in m^2."""
    (du, lu), (dv, lv) = (_sizes(x, n, s) for x, n, s in _axes_of(modes))
    return np.stack([np.outer(du, lv), np.outer(lu, dv), np.outer(lu, lv)])


def _axis(name: str, lines, k0: float, symmetry: int, upper: int, npml: int, index: tuple) -> _Axis:
    """``index``: the mean refractive index at the low and the high end, for the absorber."""
    lines = np.asarray(lines, dtype=np.float64)
    if lines.ndim != 1 or lines.size < 2 or not np.all(np.isfinite(lines)) or np.any(np.diff(lines) <= 0):
        raise ValueError(f"{name}: the grid lines have to be at least two finite, increasing numbers")
    if symmetry not in (-1, 0, 1):
        raise ValueError(f"symmetry along {name} must be -1, 0 or 1, got {symmetry}")
    if upper not in (0, 1):
        raise ValueError(f"upper along {name} must be 0 or 1, got {upper}")
    n, d = lines.size - 1, np.diff(lines)
    ends = tuple(end for end, wall in (("lo", symmetry), ("hi", upper)) if not wall)
    if n == 1 and (symmetry or upper or npml):
        raise ValueError(f"{name} has a single cell, so nothing varies along it: it takes no "
                         "symmetry and no pml")
    if npml and not ends:
        raise ValueError(f"pml along {name}: both of its ends are mirrors")
    if npml < 0 or npml * len(ends) >= n:
        raise ValueError(f"pml along {name}: {npml} absorbing cells per end do not leave a cell "
                         f"of the {n} between them")
    if n == 1:
        none = sp.csr_matrix((1, 1))
        middle = np.array([lines.mean()])
        return _Axis(lines, slice(0, 1), none, none, _to_centre(1), middle, middle, d, d)

    stretch = {"E": np.ones(n, dtype=complex), "H": np.ones(n, dtype=complex)}
    for side, n_mean in zip(("lo", "hi"), index):
        if npml and side in ends:
            cells = slice(0, npml) if side == "lo" else slice(n - npml, n)
            size = float(d[0] if side == "lo" else d[-1])
            for at in stretch:
                sigma, kappa, _ = profile(PMLParams(npml), side, at, 1.0 / (n_mean * ETA_0 * size), 1.0)
                stretch[at][cells] = kappa + 1j * sigma / (k0 * C_0 * EPSILON_0)
    if not npml:
        stretch = {at: s.real for at, s in stretch.items()}
    d_centre = d * stretch["H"]
    d_line = _line_sizes(d) * stretch["E"]
    # the complex coordinate that belongs to the stretch; it is the real one between the absorbers
    first = npml if "lo" in ends else 0
    at_line = np.concatenate([[0.0], np.cumsum(d_centre)])
    at_line = at_line - at_line[first] + lines[first]
    at_centre = 0.5 * (at_line[:-1] + at_line[1:])
    ones = np.ones(n)
    # at a magnetic wall in the middle of the last cell E is the same on both sides of it
    forward = sp.diags(1.0 / (k0 * d_centre)) @ sp.diags(
        [-np.append(ones[1:], 0.0 if upper else 1.0), ones[1:]], [0, 1])
    # On the first line a mirror makes the tangential H odd: twice the first sample over the first
    # cell. At a conductor this row only yields the surface current.
    backward = sp.diags(1.0 / (k0 * d_line)) @ sp.diags([ones, -ones[1:]], [0, -1])
    return _Axis(lines, slice(first, n - npml if "hi" in ends else n), forward.tocsr(), backward.tocsr(),
                 _to_centre(n, upper),
                 at_line[:-1], at_centre, d_line, d_centre)


def _plane(u, v, eps, pec, cut, freq, symmetry, upper, pml, bend_radius, bend_axis, theta, phi,
           mu=None) -> _Plane:
    if not (np.isfinite(freq) and freq > 0.0):
        raise ValueError(f"the frequency must be positive, got {freq}")
    shape = (np.size(u) - 1, np.size(v) - 1)
    eps = [np.array(part) for part in eps]
    if len(eps) != 3 or any(part.shape != shape for part in eps):
        raise ValueError(f"eps has to be three arrays of the shape {shape} (Eu, Ev, Ew), one value "
                         f"per cell of the plane; got {[part.shape for part in eps]}")
    live = [np.ones(shape, dtype=bool) for _ in range(3)]
    if pec is not None:
        pec = [np.asarray(part) for part in pec]
        if len(pec) != 3 or any(part.shape != shape or part.dtype != bool for part in pec):
            raise ValueError(f"pec has to be three boolean arrays of the shape {shape}")
        live = [~part for part in pec]
    edge, face = [[np.asarray(part, dtype=float) for part in parts]
                  for parts in (cut or [[np.ones(shape)] * 3] * 2)]
    if any(part.shape != shape or not np.all(part[alive] > 0.0)
           for part, alive in zip(edge + face, live + [np.ones(shape, dtype=bool)] * 3)):
        raise ValueError(f"cut has to be twice three arrays of the shape {shape}, above 0 where E is "
                         "not in a conductor")
    edge = [np.where(alive, part, 1.0) for part, alive in zip(edge, live)]
    if cut is not None and theta:
        raise NotImplementedError("a waveguide at an angle to its plane takes conductors in steps along "
                                  "the grid, not cut ones: turn the structure so that it runs along an axis, "
                                  "or leave the conformal treatment out")
    if mu is not None:
        mu = [np.array(part) for part in mu]
        if len(mu) != 3 or any(part.shape != shape or not np.all(np.isfinite(part)) or np.any(part == 0.0)
                               for part in mu):
            raise ValueError(f"mu has to be three arrays of the shape {shape}, finite and not zero")
        if theta:
            raise NotImplementedError("a waveguide at an angle to its plane with a permeability is not "
                                      "supported yet: turn the structure so that it runs along an axis")
        if not any(np.iscomplexobj(part) and part.imag.any() for part in mu):
            mu = [np.array(part.real, dtype=np.float64) for part in mu]
        # Faraday's law takes the permeability and the part of a face outside conductors as one factor
        face = [part * m for part, m in zip(face, mu)]
    # the walls on the first lines; those on the last lines carry no sample
    if shape[0] > 1 and symmetry[0] != 1:
        live[1][0, :] = live[2][0, :] = False
    if shape[1] > 1 and symmetry[1] != 1:
        live[0][:, 0] = live[2][:, 0] = False
    # the E across a magnetic wall, which lies in the middle of the last cell
    if upper[0]:
        live[0][-1, :] = False
    if upper[1]:
        live[1][:, -1] = False
    if not any(np.iscomplexobj(part) and part.imag.any() for part in eps):
        eps = [np.array(part.real, dtype=np.float64) for part in eps]     # real numbers are faster
    for part, alive in zip(eps, live):
        if not np.all(np.isfinite(part[alive])) or np.any(part[alive] == 0.0):
            raise ValueError("the permittivity must be finite and not zero; mark perfect "
                             "conductors with pec")
        part[~alive] = 1.0

    k0 = 2.0 * np.pi * freq / C_0
    mean = np.sqrt(np.abs(sum(part.real for part in eps) / 3.0))
    if mu is not None:
        mean = mean * np.sqrt(np.abs(sum(part.real for part in mu) / 3.0))
    axes = [_axis(name, x, k0, int(s), int(w), int(p), (edge[0].mean(), edge[-1].mean()))
            for name, x, s, w, p, edge in zip("uv", (u, v), symmetry, upper, pml, (mean, mean.T))]

    # the direction t of the waveguide over the plane
    if not 0.0 <= theta < 0.5 * np.pi:
        raise ValueError(f"angle_theta must be from 0 to below pi/2, got {theta}; for a waveguide "
                         "that runs backwards take direction='-'")
    a, b, c0 = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
    a, b = (0.0 if abs(x) < 1e-15 else float(x) for x in (a, b))
    c = {key: np.full(shape, c0) for key in ("lc", "cl", "ll", "cc")}
    if bend_radius is not None:
        if bend_axis not in (0, 1):
            raise ValueError("a bend needs bend_axis: 0 or 1, the axis it turns about")
        radial = 1 - bend_axis
        if symmetry[radial] or upper[radial]:
            raise ValueError(f"a bend about {'uv'[bend_axis]} has no mirror symmetry along "
                             f"{'uv'[radial]}: solve the whole plane")
        x = axes[radial]
        middle, half = 0.5 * (x.lines[0] + x.lines[-1]), 0.5 * (x.lines[-1] - x.lines[0])
        if not np.isfinite(bend_radius) or half >= abs(bend_radius) * c0:
            raise ValueError(f"bend_radius {bend_radius:g} m: the plane reaches {half:g} m from "
                             "its middle, up to the centre of curvature or beyond it")
        for key in c:
            along = x.at_line if key[radial] == "l" else x.at_centre
            part = c0 + (along - middle) / bend_radius
            if part.real.min() <= 0.0:
                raise ValueError("the stretched coordinate of the absorbing cells reaches the centre "
                                 "of curvature: take fewer absorbing cells")
            c[key] = np.broadcast_to(part[:, None] if radial == 0 else part[None, :], shape)
    elif bend_axis is not None:
        raise ValueError("bend_axis is given without bend_radius")
    if (a and (symmetry[0] or upper[0])) or (b and (symmetry[1] or upper[1])):
        raise ValueError("a waveguide at an angle has no mirror symmetry along the axis it leans "
                         "to: solve the whole plane")
    return _Plane(*axes, tuple(part.ravel() for part in eps), tuple(part.ravel() for part in live),
                  tuple(part.ravel() for part in edge), tuple(part.ravel() for part in face), k0, a, b,
                  {key: part.ravel() for key, part in c.items()})


def _highest_index(plane: _Plane, mu=None) -> float:
    """The highest refractive index among the materials that are mostly transparent."""
    values = np.concatenate([part[alive] for part, alive in zip(plane.eps, plane.live)])
    if mu is not None:
        each = sum(np.asarray(part).ravel() for part in mu) / 3.0
        values = values * np.concatenate([each[alive] for alive in plane.live])
    values = values[values.real > np.abs(values.imag)]
    if not values.size:
        raise ValueError("no transparent material in the plane: give target_index, the effective "
                         "index to search at")
    return float(np.sqrt(values).real.max())


# --------------------------------------------------------------------------- the eigenproblem


class _Operators(NamedTuple):
    """The equations of the module text as matrices. ``x`` is ``(Eu, Ev)``, with the surface
    current in place of a field in a conductor, ``h`` is ``(Hu, Hv)``:

        n E = eh h - i ee x      n h = he x - i hh h      E = alive x
        Hw = -i hw x             Dw = i dw h              Ew = dw_to_ew Dw

    ``ee`` and ``hh`` are None unless the waveguide is at an angle, and ``eh_he``, the product of the two,
    is None if it is. Where a conductor cuts an edge,
    the curl of H counts by the part outside, which is a permittivity divided by it; where it cuts
    a face, Faraday's law holds over the part outside, which is a permeability of that size."""

    eh: sp.csr_matrix
    he: sp.csr_matrix
    eh_he: sp.csr_matrix | None
    ee: sp.csr_matrix | None
    hh: sp.csr_matrix | None
    alive: np.ndarray
    hw: sp.csr_matrix
    dw: sp.csr_matrix
    dw_to_ew: np.ndarray


def _operators(plane: _Plane) -> _Operators:
    ax_u, ax_v, c = plane.u, plane.v, plane.c
    eps_u, eps_v, eps_w = (eps / part for eps, part in zip(plane.eps, plane.edge))
    mu_u, mu_v, mu_w = plane.face
    one_u, one_v = sp.identity(ax_u.n), sp.identity(ax_v.n)
    du_f, du_b = (sp.kron(m, one_v, "csr") for m in (ax_u.forward, ax_u.backward))
    dv_f, dv_b = (sp.kron(one_u, m, "csr") for m in (ax_v.forward, ax_v.backward))
    live_u, live_v, live_w = (alive.astype(float) for alive in plane.live)
    diag = sp.diags

    curl_e = sp.hstack([-dv_f @ diag(live_u), du_f @ diag(live_v)], "csr")
    curl_h = diag(live_w) @ sp.hstack([-dv_b, du_b], "csr")
    along = diag(c["ll"] / eps_w) @ curl_h
    # in a conductor the unknown is the surface current, which enters its row with the factor 1
    own_u = np.where(plane.live[0], c["cl"] * eps_u, 1.0)
    own_v = np.where(plane.live[1], c["lc"] * eps_v, 1.0)
    alive = np.concatenate([live_u, live_v])
    if not plane.tilted:
        ee = hh = None
    else:
        a, b = plane.a, plane.b
        mean_u, mean_v = sp.kron(ax_u.to_centre, one_v, "csr"), sp.kron(one_u, ax_v.to_centre, "csr")
        # Conductors: beside a wall that contains t and v, E3 = 0 gives Ew = -a Eu / c on it, and
        # Bn = 0 gives Hu = a Hw / c. Half a cell of each belongs to the sample next to the wall.
        own_u = own_u + a * a / c["cl"] * eps_u * live_u * (1.0 - mean_u @ live_w)
        own_v = own_v + b * b / c["lc"] * eps_v * live_v * (1.0 - mean_v @ live_w)
        ones = np.ones(live_u.size)
        c_h = c["cc"] + (a * a * (1.0 - mean_u @ ones) + b * b * (1.0 - mean_v @ ones)) / c["cc"]
        size_u = np.repeat(np.real(ax_u.d_centre), ax_v.n)
        size_v = np.tile(np.real(ax_v.d_centre), ax_u.n)
        face = (abs(curl_e) @ alive > 0.0).astype(float)      # faces that are not all conductor

        def lines(mean, weight):
            """The mean over the cells beside each line, by their size: the adjoint of ``mean``."""
            total = mean.T @ weight
            share = np.divide(1.0, total, out=np.zeros_like(total), where=total > 0)
            return diag(share) @ mean.T @ diag(weight)

        tilt_e = diag(live_w) @ sp.hstack([a * lines(mean_u, size_u) @ diag(live_u),
                                           b * lines(mean_v, size_v) @ diag(live_v)], "csr")
        tilt_h = sp.hstack([a * mean_u, b * mean_v], "csr")
        ee = sp.vstack([du_f @ tilt_e - b * lines(mean_v, size_v * face) @ curl_e,
                        dv_f @ tilt_e + a * lines(mean_u, size_u * face) @ curl_e], "csr")
        hh = sp.vstack([du_b @ tilt_h - b * mean_v @ curl_h,
                        dv_b @ tilt_h + a * mean_u @ curl_h], "csr")
        c = {**c, "cc": c_h}
    curl_e = diag(1.0 / mu_w) @ curl_e
    grad_e, turn_e = sp.vstack([du_f, dv_f], "csr") @ along, sp.bmat(
        [[None, diag(c["cl"] * mu_v)], [-diag(c["lc"] * mu_u), None]], "csr")
    grad_h, turn_h = -sp.vstack([du_b, dv_b], "csr") @ diag(c["cc"]) @ curl_e, sp.bmat(
        [[None, -diag(own_v)], [diag(own_u), None]], "csr")
    eh, he = (grad_e + turn_e).tocsr(), (grad_h + turn_h).tocsr()
    eh_he = None if plane.tilted else eh @ he
    if eh_he is not None and np.finfo(float).eps * abs(eh).max() * abs(he).max() > ROUNDING:
        # cells far below the wavelength: grad_e grad_h holds the curl of a gradient, which is zero, but its
        # terms, the fourth power of wavelength over cell, leave more in rounding than n^2 amounts to
        eh_he = (grad_e @ turn_h + turn_e @ grad_h + turn_e @ turn_h).tocsr()
    return _Operators(eh, he, eh_he, ee, hh, alive, curl_e, curl_h, live_w / eps_w)


def _nearest(matrix, alive: np.ndarray, shift: float, ordering: dict):
    """A function ``count -> (values, vectors)``: the ``count`` solutions of ``matrix x = value
    alive x`` closest to ``shift``, by the iteration of Arnoldi on ``(matrix - shift alive)^-1
    alive`` (Lehoucq, Sorensen and Yang, ARPACK Users' Guide, 1998). ``alive`` is 0 or 1 per row;
    rows with 0 are constraints and give no eigenvalue of their own. ``ordering`` goes to the
    sparse factorization, which is done once."""
    size = alive.size
    factors = splu((matrix - shift * sp.diags(alive)).tocsc(), **ordering)
    operator = LinearOperator((size, size), lambda x: factors.solve(alive * x.ravel()),
                              dtype=matrix.dtype)

    def closest(count: int) -> tuple[np.ndarray, np.ndarray]:
        if size <= max(DENSE, 4 * count):
            inverse, vectors = np.linalg.eig(operator @ np.eye(size))
        else:
            start = np.random.default_rng(0).standard_normal(size).astype(matrix.dtype)
            inverse, vectors = eigs(operator, k=count, v0=start, which="LM", tol=0.0)
        first = np.argsort(-np.abs(inverse), kind="stable")[:count]
        return shift + 1.0 / inverse[first], vectors[:, first]
    return closest


def _absorbed(plane: _Plane, x: np.ndarray) -> np.ndarray:
    """The share of the transverse ``|E|^2`` of each mode that lies in absorbing cells."""
    e2 = np.abs(x.reshape(2, plane.u.n, plane.v.n, -1)) ** 2
    e2 = np.einsum("i,j,kijm->ijm", np.diff(plane.u.lines), np.diff(plane.v.lines), e2)
    return 1.0 - e2[plane.u.inner, plane.v.inner].sum(axis=(0, 1)) / e2.sum(axis=(0, 1))


def _eigenmodes(plane: _Plane, num_modes: int, target: float,
                sign: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(n_eff, E, H)`` of the propagating modes near ``target``, the closest first and about
    :data:`EXTRA` more than asked for, not normalized, with ``H`` in units of E."""
    op = _operators(plane)
    half = op.alive.size
    shift = target * (1.0 + 1e-6)          # off the index itself, where a plane wave sits
    if plane.tilted:
        matrix = sp.bmat([[-1j * op.ee, op.eh], [op.he, -1j * op.hh]], "csr")
        closest = _nearest(matrix, np.concatenate([op.alive, np.ones(half)]), sign * shift, BY_COLUMNS)
    else:
        closest = _nearest(op.eh_he, op.alive, shift ** 2,
                           {**SYMMETRIC, "relax": 1} if op.alive.size >= LARGE else SYMMETRIC)
    absorber = plane.u.absorbs or plane.v.absorbs
    most = int(np.count_nonzero(op.alive))
    for more in ((1, 4, 16) if absorber else (1,)):
        count = min(more * (num_modes + EXTRA), most)
        value, x = closest(count)
        if plane.tilted:
            n_eff, x, h = sign * value, x[:half], x[half:]
        else:
            n_eff = np.sqrt(value.astype(complex))
            h = sign * (op.he @ x) / n_eff
        keep = n_eff.real > np.abs(n_eff.imag)
        if absorber:
            keep &= _absorbed(plane, op.alive[:, None] * x) < ABSORBED
        if np.count_nonzero(keep) >= num_modes:
            break
    else:
        found = ", ".join(f"{n:.5g}" for n in n_eff[keep]) or "none"
        raise ValueError(
            f"{num_modes} modes were asked for, but only {np.count_nonzero(keep)} of the "
            f"{count} solutions closest to the index {target:.5g} propagate ({found}); the others "
            f"are cut off{' or belong to the absorbing cells' if absorber else ''}. Ask for fewer "
            "modes, give a target_index close to the wanted ones, or make the plane larger if it "
            "cuts into them.")
    n_eff, x, h = n_eff[keep], x[:, keep], h[:, keep]
    d_w = 1j * (op.dw @ h)
    shape = (3, plane.u.n, plane.v.n, n_eff.size)
    e = np.concatenate([op.alive[:, None] * x, op.dw_to_ew[:, None] * d_w]).reshape(shape)
    return n_eff, e, np.concatenate([h, -1j * (op.hw @ x)]).reshape(shape)


# ------------------------------------------------------------- normalization and group index


def _normalized(modes: Modes, num_modes: int) -> Modes:
    """The first ``num_modes`` of ``modes`` (closest to the target first) by falling index, with
    the normalization, the phase and the choice within degenerate modes that :class:`Modes`
    describes."""
    n_eff = modes.n_eff
    chosen = np.zeros(n_eff.size, dtype=bool)
    chosen[:num_modes] = True
    order = np.argsort(-n_eff.real, kind="stable")
    groups: list[list[int]] = []
    for m in order:
        if groups and abs(n_eff[m] - n_eff[groups[-1][0]]) < DEGENERATE:
            groups[-1].append(m)
        else:
            groups.append([m])
    area = _areas(modes)
    sign = 1.0 if modes.direction == "+" else -1.0
    parts = []
    for group in groups:
        wanted = int(np.count_nonzero(chosen[group]))
        if not wanted:
            continue
        e, h = modes.E[..., group], modes.H[..., group]
        power = 0.25 * sign * (np.einsum("ij,ijm,ijn->mn", area[0], e[0].conj(), h[1])
                               - np.einsum("ij,ijm,ijn->mn", area[1], e[1].conj(), h[0]))
        power = power + power.conj().T
        share = np.einsum("ij,ijm,ijn->mn", area[0], e[0].conj(), e[0])
        if np.linalg.eigvalsh(power)[0] <= 0.0:
            raise ValueError(f"the mode with the index {n_eff[group[0]]:.6g} carries its power "
                             "against its direction of travel, or none at all")
        mix = scipy.linalg.eigh(share, power)[1][:, ::-1][:, :wanted]
        e, h = e @ mix, h @ mix
        transverse = e[:2].reshape(-1, wanted)
        size = np.abs(transverse)
        first = np.argmax(size >= (1.0 - 1e-6) * size.max(axis=0), axis=0)
        peak = transverse[first, np.arange(wanted)]
        turn = np.abs(peak) / peak
        parts.append((np.full(wanted, n_eff[group].mean()), e * turn, h * turn))
    n_eff, e, h = (np.concatenate(part, axis=-1) for part in zip(*parts))
    return replace(modes, n_eff=n_eff, E=e, H=h)


def _group_index(modes: Modes, plane: _Plane, target: float, low: _Plane, high: _Plane) -> np.ndarray:
    """``n + f dn/df`` from the change of the operator between the planes ``low`` and ``high``, at
    the frequencies ``f (1 -+ STEP)``: with ``x`` a mode and ``y`` the reciprocal one, the one
    travelling back,

        dn = {y, dA x} / {y, x},      {y, x} = int (Ey x Hx - Ex x Hy)_w

    in which ``{y, .}`` is the left eigenvector of the operator."""
    shape, count = modes.E.shape[1:3], modes.num_modes
    if plane.tilted:
        _, e2, h2 = _eigenmodes(plane, count, target, -1 if modes.direction == "+" else 1)
    else:
        back = modes.reversed()
        e2, h2 = back.E, back.H * ETA_0
    size_cl = np.outer(plane.u.d_centre, plane.v.d_line)
    size_lc = np.outer(plane.u.d_line, plane.v.d_centre)

    def product(e, h):
        def term(size, left, right):
            return np.einsum("ij,ijm,ijn->mn", size, left, right)
        return (term(size_cl, e2[0], h[1]) - term(size_lc, e2[1], h[0])
                - term(size_cl, h2[1], e[0]) + term(size_lc, h2[0], e[1]))

    e, h = modes.E[:2], modes.H[:2] * ETA_0
    x, y = e.reshape(-1, count), h.reshape(-1, count)
    lower, upper = _operators(low), _operators(high)
    de = (upper.eh - lower.eh) @ y
    dh = (upper.he - lower.he) @ x
    if plane.tilted:
        de = de - 1j * ((upper.ee - lower.ee) @ x)
        dh = dh - 1j * ((upper.hh - lower.hh) @ y)
    change = product(de.reshape(2, *shape, count), dh.reshape(2, *shape, count)) / (2.0 * STEP)
    # one row per reciprocal mode; those of a degenerate pair mix, hence the solution
    slope = np.diag(np.linalg.lstsq(product(e, h), change, rcond=None)[0])
    return (modes.n_eff + (slope if modes.direction == "+" else -slope)).real
