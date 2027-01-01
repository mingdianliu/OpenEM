# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Media with a permeability: the H components in them and what a time step does to those.

A medium of :mod:`openem.em` may have a relative ``permeability`` and a ``magnetic_conductivity``,
one number or one per axis. Faraday's law in it is

    mu0 mu dH/dt + s H = -curl E .

The update kernels take every medium for vacuum. Afterwards one more kernel puts the H components of
these cells right, from a table of the cells (:class:`openem.model.Permeability`), so that a scene
without such a medium runs as if there were no permeability in the program.

**At a surface** the permeability is averaged as the permittivity is, with the same rule
(:mod:`openem.mixing`) over the volume that belongs to the H component: B runs on across a surface
where the field crosses it, which asks for the harmonic mean along the normal, and H where it
lies along it, which asks for the arithmetic mean. The volume is the dual of that of an E component:
it reaches from the middle of one cell to the middle of the next along the field and over the face
of the cell across it. Conductors hold no field, so the mean is that of the rest of the volume. Where
the surface of a perfect conductor cuts the face (:mod:`openem.scene.conformal`), the permeability is
multiplied by the part of the face outside.

A complex permeability ``mu + i s / (w mu0)`` is averaged at one frequency, that of the source or of
the monitors, and taken apart again; the two parts are then held at every frequency. One with
resonances is averaged as the function of the frequency that it is.

**What does not know of a permeability** refuses the simulation (:func:`check`): incident waves that
start in a magnetic medium, far fields through one, and the loss on the faces of a conductor over a
band beside one.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from openem.cpml import EPSILON_0, MU_0
from openem.grid import normal_axis
from openem.model import Conformal, Permeability, Scene
from openem.scene import geometry, media, mirror
from openem.scene.gyrotropy import is_gyrotropic
from openem.scene._util import plane_index
from openem.scene.kinds import name_of
from openem.scene.poles import (is_conductivity, is_pec_like, split_dc_pole, stabilize_lossless,
                                trap_from_poles)
from openem.units import UM

if TYPE_CHECKING:
    import tidy3d as td

#: The magnetic conductivity of a medium is in ohm/um, that of a scene in ohm/m.
TO_SI = 1e6


def is_magnetic(medium) -> bool:
    """Whether a medium has a permeability of its own and lets a field in."""
    return bool(getattr(medium, "is_magnetic", False)) and not is_pec_like(medium)


def any_magnetic(sim: td.Simulation) -> bool:
    return is_magnetic(sim.medium) or any(is_magnetic(st.medium) for st in sim.structures)


def _filled(sim: td.Simulation, axis: int) -> tuple:
    """``(Mix, media)`` of the volumes of one component of H with the conductors left out: where a volume
    is in part in a conductor, the fractions are those of the rest. A volume in conductors alone counts as
    medium 0."""
    mix, found = geometry.mix_of_h(sim, axis, media.mix_key(sim))
    solid = np.array([is_pec_like(m) for m in found])
    if not solid.any() or not mix.cells.size:
        return mix, found
    frac = np.where(solid, 0.0, mix.frac)
    whole = frac.sum(axis=1)
    frac[whole <= 0, 0], whole[whole <= 0] = 1.0, 1.0
    return replace(mix, frac=frac / whole[:, None]), found


def averaged(sim: td.Simulation, axis: int, freq: float) -> np.ndarray:
    """The complex relative permeability that acts on a component of H, ``(nx, ny, nz)``, at the
    frequency ``freq`` (Hz); 1 in conductors, and in ferrites, which are not part of it
    (:mod:`openem.scene.gyrotropy`)."""
    mix, found = _filled(sim, axis)
    return mix.epsilon([complex(m.mu_diagonal(freq)[axis]) if is_magnetic(m) and not is_gyrotropic(m) else 1.0
                        for m in found])


def build(sim: td.Simulation, cut: Conformal | None,
          dt: float) -> tuple[Permeability | None, Conformal | None]:
    """``(the table of the H components with a permeability, the faces cut by conductors)``. A face that
    is in both goes to the first, with its part outside the conductor in its permeability."""
    if not any_magnetic(sim):
        return None, cut
    freq = media.reference_freq(sim) or 1e14
    parts = []
    for axis in range(3):
        mix, found = _filled(sim, axis)
        resonant = [is_magnetic(m) and not isinstance(m.axes_of("permeability")[axis], float) for m in found]
        values = averaged(sim, axis, freq).ravel()
        if any(resonant):
            cells, *poles = _with_poles(mix, [_terms(m, axis, dt) for m in found], np.array(resonant), dt)
            parts.append((axis, cells, *poles))
            values[cells] = 1.0
        here = np.flatnonzero(values != 1.0)
        parts.append((axis, here, values[here].real, values[here].imag * 2 * np.pi * freq * MU_0,
                      [np.zeros((here.size, 0))] * 2))
    table = _joined(parts)
    if not table.n_entry:
        return None, cut
    table.validate(mix.top.shape)
    return _beside(table, cut, mix.top.size)


def _beside(table: Permeability, cut: Conformal | None, size: int) -> tuple:
    """The table and the faces cut by conductors, with no H component in both."""
    if cut is None or not cut.n_face:
        return table, cut
    mine = table.comp.astype(np.int64) * size + table.cell
    _, at, face = np.intersect1d(mine, cut.face_comp.astype(np.int64) * size + cut.face_cell,
                                 return_indices=True)
    held = np.isinf(cut.face_part[face])                  # in a magnetic conductor: H stays zero
    part = np.ones(table.n_entry)
    part[at[~held]] = cut.face_part[face[~held]]
    left = np.ones(cut.n_face, dtype=bool)
    left[face[~held]] = False
    cut = replace(cut, face_comp=cut.face_comp[left], face_cell=cut.face_cell[left],
                  face_part=cut.face_part[left])
    table = replace(table, mu=table.mu * part, sigma=table.sigma * part,
                    b=None if table.b is None else table.b * np.repeat(part, table.n_poles))
    alive = np.ones(table.n_entry, dtype=bool)
    alive[at[held]] = False
    return table.taken(alive), cut


# ---------------------------------------------------------------------------------------------
# A permeability that depends on the frequency
#
# mu(s) = inf + sum r / (s - p), with s = -i w and the poles in conjugate pairs; a magnetic
# conductivity is the pole at 0 with the residue sigma / mu0. The mean of a cell that is cut by a
# surface, (1 - beta) <mu> + beta / <1 / mu>, has the same form, and its poles are worked out
# here. So every cell takes the same kind of step, and that the mean of media that take power
# takes power as well holds for what the solver does.
# ---------------------------------------------------------------------------------------------

def _terms(medium, axis: int, dt: float) -> tuple:
    """``(inf, p, r)`` of the permeability of a medium along an axis."""
    if not is_magnetic(medium):
        return 1.0, np.zeros(0, complex), np.zeros(0, complex)
    mu, sigma = medium.axes_of("permeability")[axis], medium.axes_of("magnetic_conductivity")[axis] * TO_SI
    poles = []
    if not isinstance(mu, float):
        kept, more = split_dc_pole(mu.pole_residue, dt)
        poles, sigma = stabilize_lossless(kept, dt=dt), sigma + more * MU_0 / EPSILON_0
    pairs = [(q, r) for a, c in poles for q, r in ((a, c), (np.conj(a), np.conj(c)))]
    pairs += [(0.0, sigma / MU_0)] if sigma else []
    return medium.mu_inf[axis], *(np.array([pair[i] for pair in pairs], dtype=complex) for i in range(2))


def _inverse(inf: np.ndarray, p: np.ndarray, r: np.ndarray) -> tuple:
    """``1 / mu`` of ``n`` permeabilities in the same form: ``inf`` ``(n,)``, ``p`` and ``r`` ``(n, k)``.

    The zeros of ``inf + sum r / (s - p)`` are the eigenvalues of ``diag(p) - 1 r^T / inf``, and the
    residue of the inverse at one of them is one over the slope of ``mu`` there."""
    k = p.shape[1]
    zeros = np.linalg.eigvals(p[:, :, None] * np.eye(k) - r[:, None, :] / inf[:, None, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        out = -1.0 / np.sum(r[:, None, :] / (zeros[:, :, None] - p[:, None, :]) ** 2, axis=-1)
    return 1.0 / inf, zeros, np.where(np.isfinite(out), out, 0.0)      # not finite: two equal poles


def _with_poles(mix, terms: list, resonant: np.ndarray, dt: float) -> tuple:
    """``(cells, mu, sigma, (am1, b))`` of the cells that hold a medium whose permeability has poles; the
    last two are ``(n, k)``, with zeros where a cell has fewer."""
    pure = np.flatnonzero(resonant[mix.top.reshape(-1)])
    pure = pure[~np.isin(pure, mix.cells)]
    some = (mix.frac[:, resonant] > 0).any(axis=1) if mix.cells.size else np.zeros(0, dtype=bool)
    frac = np.concatenate([np.eye(len(terms))[mix.top.reshape(-1)[pure]], mix.frac[some]])
    beta = np.concatenate([np.zeros(pure.size),
                           np.zeros(int(some.sum())) if mix.volumetric else mix.beta[some]])
    cells = np.concatenate([pure, mix.cells[some]])

    rows, which = np.unique(np.column_stack([frac, beta]), axis=0, return_inverse=True)
    which, (f, beta) = which.ravel(), (rows[:, :-1], rows[:, -1])

    def mean(parts):                                    # of permeabilities or of their inverses
        return (sum(f[:, i] * inf for i, (inf, _, _) in enumerate(parts)),
                np.concatenate([np.broadcast_to(p, (len(f), p.size)) for _, p, _ in parts], axis=1),
                np.concatenate([f[:, i, None] * r for i, (_, _, r) in enumerate(parts)], axis=1))
    inf, p, r = mean(terms)
    if beta.any():
        inverses = [tuple(v[0] for v in _inverse(np.array([inf]), p[None], r[None])) for inf, p, r in terms]
        inf_h, p_h, r_h = _inverse(*mean(inverses))
        inf = (1 - beta) * inf + beta * inf_h
        p = np.concatenate([p, p_h], axis=1)
        r = np.concatenate([(1 - beta)[:, None] * r, beta[:, None] * r_h], axis=1)
    sigma, am1, b = _steps(p, r, dt)
    return cells, inf[which], sigma[which], (am1[which], b[which])


def _steps(p: np.ndarray, r: np.ndarray, dt: float) -> tuple:
    """``(sigma, am1, b)`` of poles ``(n, k)``: what is a magnetic conductivity (ohm/m), and the
    coefficients of a step of the others, one for each conjugate pair."""
    size = np.abs(p)
    p = np.where(np.abs(p.imag) <= 1e-9 * size, p.real, p)
    flat = is_conductivity(p, r / 2, dt)                # r is that of the whole pole, not of a pair
    sigma = np.sum(np.where(flat, r.real, 0.0), axis=1) * MU_0
    r = np.where(flat | (p.imag < 0), 0.0, np.where(p.imag > 0, r, r / 2))
    p = np.where(flat, 0.0, np.where(p.real > 0, 1j * p.imag, p))       # above 0 by rounding alone
    return sigma, *trap_from_poles(p, r, dt)


def _joined(parts: list) -> Permeability:
    """One table of the parts ``(axis, cells, mu, sigma, (am1, b))``."""
    comp = np.concatenate([np.full(cells.size, axis, dtype=np.int32) for axis, cells, *_ in parts])
    cell, mu, sigma = (np.concatenate([part[i] for part in parts]) for i in (1, 2, 3))
    used = [b != 0 for *_, (_, b) in parts]
    ofs = np.concatenate([[0], np.cumsum(np.concatenate([u.sum(axis=1) for u in used]))]).astype(np.int32)
    plain = (comp, cell.astype(np.int64), mu, sigma)
    if not ofs[-1]:
        return Permeability(*plain)
    return Permeability(*plain, ofs, *(np.concatenate([part[4][i][u] for part, u in zip(parts, used)])
                                       for i in range(2)))


def on_plane(sim: td.Simulation, normal: int, at: int, freq: float) -> tuple | None:
    """The complex permeability that acts on Hx, Hy and Hz in the cells ``at`` along the axis
    ``normal``, as arrays over the two other axes; None where no magnetic medium reaches them."""
    if not reaches(sim, normal, at):
        return None
    if reaches(sim, normal, at, is_gyrotropic):
        raise NotImplementedError(IN_FERRITE)
    sim = mirror.complete(sim)
    return tuple(np.take(averaged(sim, axis, freq), at, axis=normal) for axis in range(3))


def reaches(sim: td.Simulation, normal: int, at: int, which=is_magnetic) -> bool:
    """Whether a medium for which ``which`` holds, a magnetic one, reaches the cells ``at`` along the axis
    ``normal`` or those before them."""
    sim = mirror.complete(sim)
    edges = np.asarray(getattr(sim.grid.boundaries, "xyz"[normal]))
    low, high = edges[max(at - 1, 0)], edges[at + 1]
    return which(sim.medium) or any(
        st.geometry.bounds[0][normal] < high and st.geometry.bounds[1][normal] > low
        for st in sim.structures if which(st.medium))


# ---------------------------------------------------------------------------------------------
# What does not know of a permeability
# ---------------------------------------------------------------------------------------------

IN_FERRITE = ("a mode in a cross-section with a ferrite is not supported yet: put the plane of the mode "
              "outside the ferrite")
#: Sources that work out the H of their wave from the permittivity where they start
WAVES = ("PlaneWave", "GaussianBeam", "AstigmaticGaussianBeam", "TFSF")
#: Monitors that work out what leaves through their surface from the permittivity there
FAR = ("FieldProjectionAngleMonitor", "FieldProjectionCartesianMonitor", "FieldProjectionKSpaceMonitor",
       "DirectivityMonitor", "DiffractionMonitor")


def _on_faces(magnetic: np.ndarray, grid, bounds: tuple) -> bool:
    """Whether a marked cell lies within a cell of a face of the box ``bounds`` ((lo, hi), um), a
    rectangle being a box with one face. A face outside the domain has none."""
    edges = [np.asarray(a.edges, dtype=np.float64) / UM for a in grid.axes]
    window = [slice(max(int(np.searchsorted(x, lo, "right")) - 1, 0), int(np.searchsorted(x, hi, "left")) + 1)
              for x, lo, hi in zip(edges, *bounds)]
    thin = any(hi == lo and x.size > 2 for x, lo, hi in zip(edges, *bounds))
    for axis, x in enumerate(edges):
        if x.size == 2 or (thin and bounds[0][axis] != bounds[1][axis]):
            continue
        for face in {bounds[0][axis], bounds[1][axis]}:
            if x[0] <= face <= x[-1]:
                k = int(np.argmin(np.abs(x - face)))
                at = list(window)
                at[axis] = slice(max(k - 1, 0), k + 1)
                if magnetic[tuple(at)].any():
                    return True
    return False


def check(sim: td.Simulation, scene: Scene) -> None:
    """Refuse what would take a magnetic medium for a dielectric one."""
    tables = [t for t in (scene.permeability, scene.gyrotropy) if t is not None]
    if not tables:
        return
    magnetic, poled = np.zeros(scene.shape, dtype=bool), np.zeros(scene.shape, dtype=bool)
    for table in tables:
        magnetic.reshape(-1)[table.cell] = True
    if scene.gyrotropy is not None:
        poled.reshape(-1)[scene.gyrotropy.cell] = True
    if scene.permeability is not None:
        poled.reshape(-1)[scene.permeability.cell[scene.permeability.n_poles > 0]] = True

    def refuse(what: str, instead: str) -> None:
        raise NotImplementedError(f"{what} in a magnetic medium (permeability) is not supported yet: "
                                  f"{instead}")

    for source in sim.sources:
        if name_of(source) in WAVES and _on_faces(magnetic, scene.grid, source.bounds):
            refuse(f"a {name_of(source)} whose plane or box lies", "keep it a cell or more outside the "
                   "medium, or drive the medium by a mode, a port or a current")
    for monitor in sim.monitors:
        if name_of(monitor) in FAR and _on_faces(magnetic, scene.grid, monitor.bounds):
            refuse(f"the {name_of(monitor)} {monitor.name!r}", "put its surfaces outside the medium")
        if name_of(monitor) == "MediumMonitor" and scene.gyrotropy is not None:
            raise NotImplementedError("a MediumMonitor in a simulation with a ferrite is not supported yet: "
                                      "the permeability of the ferrite is a tensor")
    # the modes of a monitor are worked out beside the run or after it, and this is before
    for plane in (*sim.sources, *sim.monitors):
        if (spec := getattr(plane, "mode_spec", None)) is None:
            continue
        axis = normal_axis(plane.size)
        at = min(plane_index(scene.grid, axis, plane.center[axis]), scene.shape[axis] - 1)
        if reaches(sim, axis, at, is_gyrotropic):
            raise NotImplementedError(IN_FERRITE)
        if spec.angle_theta and reaches(sim, axis, at):
            refuse("the mode of a waveguide at an angle to its plane", "turn the structure so that it runs "
                   "along an axis")
    if scene.tilt is not None:
        refuse("a plane wave with the same angle at every frequency (FixedAngleSpec) and a body",
               "use an angle at one frequency")
    for (axis, side), layer in scene.pml.items():
        at = [slice(None)] * 3
        at[axis] = slice(0, layer.num_layers) if side == "lo" else slice(-layer.num_layers, None)
        if layer.num_layers and poled[tuple(at)].any():
            refuse("a perfectly matched layer", "where the permeability depends on the frequency the fields "
                   "may grow in one; take em.Absorber there, or end the medium before it")
    for plane in scene.one_way:
        at = [slice(None)] * 3
        at[plane.axis] = slice(max(plane.node - 1, 0), plane.node + 1)
        if magnetic[tuple(at)].any():
            refuse("a plane that lets waves out", "end the medium before it, or use an absorbing layer")
    loss = scene.surface_loss
    if loss is not None and loss.n_entry and loss.after_curl(scene.dt):
        size = magnetic.size
        mine = np.concatenate([t.comp.astype(np.int64) * size + t.cell for t in tables])
        if np.isin(loss.comp.astype(np.int64) * size + loss.cell, mine).any():
            refuse("the loss of a conductor over a band, of one that conducts badly, or of one whose round "
                   "or slanted surface cuts the cells,",
                   "make the conductor perfect (PECMedium), or leave a layer of vacuum between the two, one "
                   "cell thick along a wall on the grid lines and two along a round or slanted one. A good "
                   "conductor with its loss at one frequency and its surface in steps (no timestep_reduction "
                   "in SurfaceImpedance) may touch the medium")
