# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Maxwell's equations in the domain of frequency on a mesh of tetrahedra.

With the time dependence ``exp(-i w t)``, the wave number k and the impedance Z0 of empty space, the
electric field obeys

    curl (v curl E) - k^2 e E = i k Z0 J .

Multiplied by an edge function W and integrated (J. Jin, "The Finite Element Method in
Electromagnetics", chapter 9) this is

    integral (curl W . v curl E - k^2 W . e E)  -  i k (Z0 / Z) integral along a surface of W . E
        =  i k Z0 integral W . J

with the surface impedance Z of a wall, or of a sheet inside the domain that carries the current E / Z.
On a perfect conductor the field along it is given, which takes unknowns away; a surface without any
condition is a magnetic wall.

:class:`Problem` is this for one mesh. Lengths are in the unit of the mesh, and fields in volts per
that unit, so that the integral of a field along a line is a voltage in volts.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.linalg import block_diag, sqrtm

from openem.cpml import ETA_0
from openem.em.constants import C_0
from openem.fem import assembly, linear
from openem.fem.guide import Modes, Section
from openem.fem.space import Space, arranged

#: Shortest mean edge, in wavelengths over 2 pi, that the edge functions alone resolve: below it their fields
#: lose more than 1e-4, which the residual does not show
SHORTEST = 1e-4
#: What changes with the frequency is taken for resonances from the matrices at this many frequencies over the
#: range that they lie in, widened by this share at both ends
OVER_A_BAND, WIDER = 5, 0.05
#: The fields of resonances are right to this, and their frequencies to its square
ROUGHLY = 1e-7


@dataclass
class Surface:
    """Triangles with a surface impedance.

    Attributes:
        triangles: ``(n, 6)`` nodes in the order of Gmsh.
        impedance: Function of the frequency (Hz) in ohm; an infinite one leaves a magnetic wall.
        direction: For a sheet that carries current in one direction only: a function of points
            ``(..., 3)`` in the unit of the mesh that returns unit vectors along the surface.
        flow: For a port: a function of points that returns the current density of a total current of 1 A, in
            1 / unit of the mesh. The voltage of the port is the integral of the field times it.
        metal: Whether it is the surface of a conductor, which ends the modes of a wave port.
    """

    triangles: np.ndarray
    impedance: Callable
    direction: Callable | None = None
    flow: Callable | None = None
    metal: bool = False


@dataclass
class PlaneWave:
    """A wave in the medium around everything, ``polarization exp(i k index direction . x)``, in volts per
    unit of the mesh."""

    direction: np.ndarray
    polarization: np.ndarray
    index: complex = 1.0
    permeability: complex = 1.0

    def electric(self, k: float, xp=np) -> Callable:
        """A function of points, as arrays of the library ``xp``."""
        return self._along(k, xp.asarray(self.polarization), xp)

    def curl(self, k: float, xp=np) -> Callable:
        """The curl of the electric field, which is ``i k Z0`` times permeability and magnetic field."""
        turned = 1j * k * self.index * np.cross(self.direction, self.polarization)
        return self._along(k, xp.asarray(turned), xp)

    def _along(self, k: float, vector, xp) -> Callable:
        direction = xp.asarray(self.direction, dtype=np.float64)
        return lambda x: vector * xp.exp(1j * k * self.index * (x @ direction))[..., None]


def _machine(gpu: bool | None) -> tuple:
    """The array library, the class of the elements and that of the linear solver."""
    if gpu is None:
        try:
            import cupy
            gpu = cupy.cuda.runtime.getDeviceCount() > 0
        except Exception:                                    # no cupy, or no driver behind it
            gpu = False
    if not gpu:
        return np, assembly.Cells, linear.SuperLU
    import cupy

    from openem.fem import cudss
    from openem.fem import gpu as on_gpu
    cudss.library()
    return cupy, on_gpu.Cells, cudss.CuDSS


def tensor(value) -> np.ndarray:
    """A number, three of them or a matrix as a matrix."""
    value = np.asarray(value, dtype=np.complex128)
    return value * np.eye(3) if value.ndim == 0 else np.diag(value) if value.ndim == 1 else value


class Problem:
    """A mesh with its media and surfaces.

    Args:
        nodes: ``(n, 3)``.
        cells: Elements ``(n, 10)``, nodes in the order of Gmsh.
        bodies: The body each element belongs to.
        media: For every body a pair of functions of the frequency (Hz), the relative permittivity
            and permeability: a number, a diagonal or a symmetric matrix.
        unit: Micrometres per unit of the mesh.
        order: Order of the edge functions.
        conductors: Triangles ``(n, 6)`` on perfect conductors.
        ends: Triangles on the walls behind matched layers, which stop what is scattered.
        surfaces: Those with an impedance.
        matched: The bodies that lie in ``layers``, whose strength is that at the frequency
            ``middle``; it goes with 1 / frequency, which keeps what the layers absorb the same.
        same: For every node the one it is the same as, for periodic sides (:class:`openem.fem.space.Space`).
        shifted: For every node how far it lies from that one: the sum of 1, 2 and 4 for a period along x, y
            and z.
        turns: The factors by which the fields grow over a period along x, y and z, as a function of the
            frequency (Hz): three numbers of size 1. By default the fields of two sides are the same.
        potentials: Whether to take the part of the field without a curl from potentials
            (:mod:`openem.fem.space`). That holds at any frequency down to zero, where the edge functions
            alone lose digits with elements much smaller than the wavelength.
        gpu: Whether to work on a GPU; by default if there is one.
    """

    def __init__(self, nodes, cells, bodies, media, *, unit: float = 1.0, order: int = 2, conductors=None,
                 ends=None, surfaces=(), matched=(), layers: assembly.Layers | None = None,
                 middle: float = 0.0, same=None, shifted=None, turns=None, potentials: bool = False,
                 gpu: bool | None = None):
        self.nodes, self.order, self.unit = np.asarray(nodes, dtype=np.float64), order, unit
        self.cells, self.bodies, self.media = arranged(cells, same), np.asarray(bodies), list(media)
        self.layers, self.middle = layers, middle
        self.surfaces = list(surfaces)
        self.turns = turns
        self.space = Space(self.nodes, self.cells, order, potentials, same, None if turns is None else
                           shifted)
        kind = self.space.kind
        corner = self.nodes[self.cells[:, :4]]
        self.length = np.linalg.norm(corner[:, 1:] - corner[:, :1], axis=2).mean()
        self.straight = assembly.flat(self.nodes, self.cells)
        self.walls, self.ends = (arranged(np.empty((0, 6), dtype=int) if t is None else t, same)
                                 for t in (conductors, ends))
        self.on_walls, self.on_ends = (self.space.along_triangles(t) for t in (self.walls, self.ends))
        self.fixed = np.zeros(self.space.count, dtype=bool)
        self.fixed[self.on_walls] = self.fixed[self.on_ends] = True
        if potentials:
            self.equations = self.space.split(self.fixed, np.concatenate([self.walls, self.ends]))
        else:
            self.equations = np.where(self.fixed, -1, np.cumsum(~self.fixed) - 1)
        self.free = np.nonzero(self.equations >= 0)[0]
        self.size = int(self.equations.max()) + 1
        # adds up what belongs to one equation: the nodes of a conductor share theirs
        self.gather = sparse.csr_array((np.ones(len(self.free)), (self.equations[self.free], self.free)),
                                       shape=(self.size, self.space.count))
        rows = self.equations[self.space.unknowns]
        self.triangles = [arranged(s.triangles, same) for s in self.surfaces]
        self.along = [self.space.on_triangles(t) for t in self.triangles]
        self.sheets = [assembly.surface(self.nodes[t], kind, s.direction)
                       for s, t in zip(self.surfaces, self.triangles)]
        xp, cells, solver = _machine(gpu)
        self.pattern = linear.Pattern([rows, *(self.equations[a] for a in self.along)], self.size, xp,
                                      turns is not None)
        if turns is not None:                         # those with a part on a side that is not the same
            self.beyond = np.any(self.space.shifts(self.cells), axis=1)
        self.matched = set(matched)
        in_layers = np.isin(np.arange(len(self.media)), list(matched))
        self.volumes = cells(self.nodes, self.cells, kind, rows, self.bodies, in_layers, self.pattern)
        self.solver = solver(self.pattern)

    def wave_number(self, freq: float) -> float:
        """That of empty space, in the unit of the mesh."""
        return 2 * np.pi * freq / C_0 * self.unit

    def tensors(self, freq: float) -> tuple[np.ndarray, np.ndarray]:
        """The inverse permeability and the permittivity of every body."""
        return (np.array([np.linalg.inv(tensor(mu(freq))) for _, mu in self.media]),
                np.array([tensor(eps(freq)) for eps, _ in self.media]))

    def _layers(self, freq: float) -> assembly.Layers | None:
        if self.layers is None:
            return None
        return replace(self.layers, strength=self.layers.strength * self.middle / freq)

    def matrix(self, freq: float) -> np.ndarray:
        """The entries of the matrix at a frequency."""
        k = self.wave_number(freq)
        if k * self.length < SHORTEST and not self.space.kind.potentials:
            raise ValueError(f"at {freq:.6g} Hz an element is {k * self.length / 2 / np.pi:.1e} of a "
                             "wavelength, too little for the edge functions alone: take potentials=True")
        out = self.volumes.values(k, *self.tensors(freq), self._layers(freq))
        self._add_surfaces(out, freq, k)
        return out[:-1] if self.turns is None else self._turned(out, freq, k)

    def _turned(self, values, freq: float, k: float):
        """Both halves of the matrix from the upper one without the factors between periodic sides."""
        lower = values.copy()
        for part, small in self.volumes.small(k, *self.tensors(freq), self._layers(freq), self.beyond):
            self.pattern.add_turned(values, lower, self.equations[self.space.unknowns[part]], small,
                                    self._turns(self.cells[part], freq))
        for s, t, rows, small in zip(self.surfaces, self.triangles, self.along, self.sheets):
            i, j = np.triu_indices(rows.shape[1])
            self.pattern.add_turned(values, lower, self.equations[rows], -1j * k * ETA_0 / s.impedance(
                freq) * small[:, i, j], self._turns(t, freq))
        return self.pattern.xp.concatenate([values[:-1], lower[:-1]])

    def _add_surfaces(self, values, freq: float, k: complex) -> None:
        for s, rows, small in zip(self.surfaces, self.along, self.sheets):
            i, j = np.triu_indices(rows.shape[1])
            small = -1j * k * ETA_0 / s.impedance(freq) * small[:, i, j]
            self.pattern.add_small(values, self.equations[rows], small)

    def _parts(self, freq: float) -> tuple:
        """The entries of the curls and of the fields, apart, with the media at a frequency."""
        (v, e), layers = self.tensors(freq), self._layers(freq)
        return self.volumes.values(1.0, v, 0 * e, layers), -self.volumes.values(1.0, 0 * v, e, layers)

    def _at_their_own(self, ks: np.ndarray, x, low: float, high: float) -> np.ndarray:
        """The wave numbers ``ks`` of the fields ``x`` with media, layers and surfaces at the frequency of
        each, or at the nearer end of the range from low to high. What the matrices give for one field is
        smooth over the frequency: it is calculated at a few frequencies, and a polynomial through these
        gives it between them."""
        xp, unit = self.pattern.xp, self.wave_number(1.0)
        nodes = np.cos(np.pi * (np.arange(OVER_A_BAND) + 0.5) / OVER_A_BAND)
        given = np.empty((len(nodes), 3, len(ks)), dtype=np.complex128)
        for n, t in enumerate(nodes):
            f = (low + high + t * (high - low)) / 2
            curls, fields = self._parts(f)
            surfaces = xp.zeros_like(curls)
            self._add_surfaces(surfaces, f, 1.0)
            for m, values in enumerate((curls, surfaces, fields)):
                form = (x * self.pattern.product(values[:-1])(x)).sum(0)
                given[n, m] = linear.host(form)
        out = ks
        for _ in range(20):
            t = np.clip((2 * out.real / unit - low - high) / (high - low), -1, 1)
            weights = [np.prod([(t - b) / (a - b) for b in nodes if b != a], axis=0) for a in nodes]
            curls, surfaces, fields = np.einsum("nk,nmk->mk", weights, given)
            last, out = out, np.sqrt((curls + out * surfaces) / fields)
            if np.all(np.abs(out - last) <= 1e-12 * np.abs(last)):
                break
        return out

    def resonances(self, freq: float, count: int = 1, reach: float = math.inf
                   ) -> tuple[np.ndarray, np.ndarray]:
        """The ``count`` resonances nearest to a frequency, or those of them whose frequency squared is no
        further from its square than ``reach``, in Hz^2: their complex frequencies f in Hz, in the order of
        their distance, and their fields as unknowns ``(unknowns, n)``, with an integral of eps E . E of one
        for each and zero for two of them. The quality factor is ``-f.real / (2 f.imag)``.

        Without sources k^2 is an eigenvalue of the curls K and the surfaces against the fields M. With
        (K - k0^2 M)^-1 K it becomes k^2 / (k^2 - k0^2), which is the further from one the nearer k^2 is to
        k0^2, and zero for the gradients, which crowd at k = 0 in the equation: what a rounding error brings
        of them goes away with the next step. Media and surfaces that change with the frequency are then
        taken at the frequency of each mode, no further than an octave away, with its field as it is; search
        near the mode for more digits."""
        xp, near = self.pattern.xp, self.wave_number(freq)
        reach = reach * self.wave_number(1.0) ** 2 / near ** 2
        curls, fields = self._parts(freq)
        self._add_surfaces(curls, freq, near)
        curls, fields = curls[:-1], fields[:-1]
        self.solver.factor(curls - near ** 2 * fields)
        times, stored = self.pattern.product(curls), self.pattern.product(fields)

        def after(x):
            return xp.asarray(self.solver.solve(times(x), aim=ROUGHLY / 10))

        def chosen(found, missed):
            with np.errstate(divide="ignore", invalid="ignore"):
                away = 1 / (found - 1)                                            # k^2 / k0^2 - 1
            order = np.argsort(np.abs(away))
            order = order[away.real[order] > 1e-6 - 1]
            within = min(count, int(np.sum(np.abs(away[order]) <= reach)))
            first = order[:min(count, within + 1)]           # the next one as well, so that none is missing
            right = missed[first] <= ROUGHLY * np.abs(found[first] - 1)
            return order[:within] if len(first) and np.all(right) else None
        start = after(xp.asarray(np.random.default_rng(0).standard_normal((self.size, linear.AT_ONCE)) + 0j))
        _, x = linear.eigenvectors(after, start, chosen, xp)
        if not x.shape[1]:
            return np.empty(0, dtype=np.complex128), np.empty((self.space.count, 0), dtype=np.complex128)
        x = x / xp.linalg.norm(x, axis=0)
        x = x @ xp.asarray(np.linalg.inv(sqrtm(linear.host(x.T @ stored(x)))))
        ks = np.sqrt(linear.host((x * times(x)).sum(0)))      # its error is the square of that of the field
        ks = np.where(ks.real < 0, -ks, ks)
        low, high = (float(np.clip(f / near, 0.5, 2)) * freq for f in (ks.real.min(), ks.real.max()))
        low, high = (1 - WIDER) * low, (1 + WIDER) * high
        if self.surfaces or self.layers is not None or not np.array_equal(
                self.tensors(low), self.tensors(high)):
            ks = self._at_their_own(ks, x, low, high)
        order = np.argsort(np.abs(ks - near))
        out = np.zeros((self.space.count, len(ks)), dtype=np.complex128)
        out[self.free] = linear.host(x)[self.equations[self.free]][:, order]
        return ks[order] * freq / near, out

    def solve(self, freq: float, sides: np.ndarray, given: np.ndarray | None = None,
              more: tuple | None = None) -> np.ndarray:
        """All unknowns ``(unknowns, cases)`` for the right-hand sides ``sides`` of the same shape, with the
        unknowns on conductors as in ``given`` (zero by default). With ``more``, ``(at, U, C)``, the matrix
        has the full term ``U C U^T`` as well, with the rows ``at`` of U, whose others are zero."""
        out = np.zeros(sides.shape, dtype=np.complex128)
        if given is not None:
            out[self.fixed] = given[self.fixed]
            sides = sides - self._times(freq, out)
        self.solver.factor(self.matrix(freq))
        x = self.solver.solve(self.gather @ sides, more and (self.gather[:, more[0]] @ more[1], more[2]))
        out[self.free] = x[self.equations[self.free]]
        if not self.solver.residual < linear.DOUBTFUL:
            warnings.warn(f"the solution at {freq:.6g} Hz leaves {self.solver.residual:.1e} of its sources: "
                          "the elements are too small for the wavelength, or differ too much in size",
                          stacklevel=3)
        return out

    def flows(self) -> np.ndarray:
        """For every port the integrals of the functions times its current density, ``(unknowns, ports)``:
        what makes a voltage of a field, and a source of a current."""
        out = []
        for s, t, rows in zip(self.surfaces, self.triangles, self.along):
            if s.flow is not None:
                small = assembly.along(self.nodes[t], self.space.kind, s.flow)
                out.append(np.bincount(rows.ravel(), small.ravel(), self.space.count))
        return np.array(out).reshape(-1, self.space.count).T

    def sources(self, freq: float, flows: np.ndarray, volts: np.ndarray, resistances) -> np.ndarray:
        """The right-hand sides ``(unknowns, cases)`` of ports with the source voltages ``volts``
        ``(ports, cases)`` in series with their resistances (ohm)."""
        return -1j * self.wave_number(freq) * ETA_0 * (flows / resistances) @ volts

    def section(self, triangles: np.ndarray, axis: int) -> Section:
        """The cross-section of a guide that ends on ``triangles``, which are among the surfaces with the
        impedance of empty space (:data:`openem.cpml.ETA_0`)."""
        conducting = self.fixed.copy()
        for s, t in zip(self.surfaces, self.triangles):
            conducting[self.space.along_triangles(t) if s.metal else []] = True
        return Section(self.space, arranged(triangles, self.space.same), axis, conducting)

    def guided(self, freq: float, section: Section, index: int, near: float = 0.0) -> Modes:
        """The modes of a cross-section that a port for the mode ``index`` needs, or for one with about the
        effective index ``near``."""
        v, e = self.tensors(freq)
        at = self.bodies[section.cells]
        return section.enough(self.wave_number(freq), v[at], e[at], index, near)

    def fed(self, freq: float, modes: list, waves: list, sides=0) -> tuple:
        """The fields with waves that enter through the cross-sections of guides.

        Args:
            modes: The :class:`openem.fem.guide.Modes` of each cross-section.
            waves: For each of them the amplitudes of its modes that enter, ``(modes, cases)``, in the square
                root of a watt.
            sides: Other right-hand sides, ``(unknowns, cases)``.

        Returns:
            ``(unknowns, leaving)``: the fields ``(unknowns, cases)``, and the amplitudes of the modes that
            leave, as ``waves`` has them.
        """
        k = self.wave_number(freq)
        parts = [m.port(k) for m in modes]
        sides = np.zeros((self.space.count, waves[0].shape[1]), dtype=np.complex128) + sides
        for m, wave in zip(modes, waves):
            sides[m.at] -= 2j * k * ETA_0 * (m.currents @ wave)
        out = self.solve(freq, sides, more=(np.concatenate([m.at for m in modes]),
                                            block_diag(*(up for up, _ in parts)),
                                            block_diag(*(small for _, small in parts))))
        return out, [m.currents.T @ out[m.at] / 2 - wave for m, wave in zip(modes, waves)]

    def scattered(self, freq: float, waves, around, at_ends=None) -> np.ndarray:
        """What bodies and surfaces scatter of plane waves, as unknowns ``(unknowns, waves)``.

        With the incident field Ei, which obeys the equation of the medium ``around`` (a pair like those of
        ``media``), the scattered one has the sources of the differences of the media, the field -Ei along
        perfect conductors, and on the other surfaces what Ei leaves of their conditions. On the
        ``ends`` it is zero, or what the functions of points ``at_ends`` give, one for every wave."""
        k, (v, e) = self.wave_number(freq), self.tensors(freq)
        v0, e0 = np.linalg.inv(tensor(around[1](freq))), tensor(around[0](freq))
        differs = [b for b in range(len(self.media)) if np.abs(v[b] - v0).max() > 1e-12 * np.abs(v0).max()
                   or np.abs(e[b] - e0).max() > 1e-12 * np.abs(e0).max()]
        sides = np.zeros((self.space.count, len(waves)), dtype=np.complex128)
        given, factors = np.zeros_like(sides), self._factors(freq)
        if differs:
            sides += self._differences(freq, waves, {b: (v0 - v[b], k * k * (e[b] - e0)) for b in differs})
        for n, wave in enumerate(waves):
            electric, curl = wave.electric(k), wave.curl(k)
            for s, t, rows in zip(self.surfaces, self.triangles, self.along):
                x = self.nodes[t]
                small = assembly.along(x, self.space.kind, lambda p: curl(p) @ v0.T, self.space.outward(t))

                def current(p):
                    if s.direction is None:
                        return electric(p)
                    d = s.direction(p)
                    return d * np.sum(d * electric(p), axis=-1, keepdims=True)
                lost = assembly.along(x, self.space.kind, current)
                small = small + 1j * k * ETA_0 / s.impedance(freq) * lost
                np.add.at(sides[:, n], rows, small * self._turns(t, freq).conj())
            given[self.on_walls, n] = self.space.interpolate(lambda x: -electric(x), self.walls, factors)
        given[self.on_ends] = 0.0
        for n, field in enumerate(at_ends or ()):
            given[self.on_ends, n] = self.space.interpolate(field, self.ends, factors)
        return self.solve(freq, sides, given)

    def _differences(self, freq: float, waves, bodies: dict) -> np.ndarray:
        """The integrals over ``{body: (V, E)}`` of curl W . V curl Ei + W . E Ei for every wave Ei."""
        xp, k = self.pattern.xp, self.wave_number(freq)
        out, straight = xp.zeros((len(waves), self.space.count), dtype=np.complex128), self.straight
        for (b, tensors), even in itertools.product(bodies.items(), (True, False)):
            curls, fields = (xp.asarray(t.T) for t in tensors)
            if b in self.matched:
                sources = [self._layers(freq).sources(w, k, curls, fields, xp) for w in waves]
            else:
                sources = [(lambda x, f=w.curl(k, xp): f(x) @ curls,
                            lambda x, f=w.electric(k, xp): f(x) @ fields) for w in waves]
            which = np.nonzero((self.bodies == b) & (straight == even))[0]
            for part in np.split(which, np.arange(assembly.BLOCK, len(which), assembly.BLOCK)):
                small = assembly.within(
                    xp.asarray(self.nodes[self.cells[part]]), self.space.kind,
                    *(lambda x, at=at: xp.stack([pair[at](x) for pair in sources], axis=-1) for at in (0, 1)),
                    straight=even, xp=xp)
                if self.turns is not None:
                    small *= xp.asarray(self._turns(self.cells[part], freq).conj())[..., None]
                rows = xp.asarray(self.space.unknowns[part])
                for n, values in enumerate(out):
                    linear.add_at(values, rows, small[..., n], xp)
        return (out if xp is np else out.get()).T

    def _times(self, freq: float, given: np.ndarray) -> np.ndarray:
        """The matrix times unknowns that are zero but on conductors."""
        k, out = self.wave_number(freq), np.zeros_like(given)
        marked = np.any(given != 0, axis=1)
        touched = marked[self.space.unknowns].any(axis=1)
        for part, small in self.volumes.small(k, *self.tensors(freq), self._layers(freq), touched):
            rows, (i, j) = self.space.unknowns[part], assembly.pairs(self.space.kind)
            full = np.empty((len(part), rows.shape[1], rows.shape[1]), dtype=np.complex128)
            full[:, i, j] = full[:, j, i] = small
            turns = self._turns(self.cells[part], freq)[..., None]
            np.add.at(out, rows, turns.conj() * (full @ (turns * given[rows])))
        for s, t, rows, small in zip(self.surfaces, self.triangles, self.along, self.sheets):
            turns = self._turns(t, freq)[..., None]
            np.add.at(out, rows, -1j * k * ETA_0 / s.impedance(freq) * turns.conj() * (
                small @ (turns * given[rows])))
        return out

    def _turns(self, cells: np.ndarray, freq: float) -> np.ndarray:
        """:meth:`openem.fem.space.Space.turns` at a frequency."""
        return self.space.turns(cells, self._factors(freq))

    def _factors(self, freq: float):
        return (1, 1, 1) if self.turns is None else self.turns(freq)
