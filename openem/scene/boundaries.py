# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Boundary types, CPML coefficients, Absorber conductivity, and failing closed on boundary
topology.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from openem import cpml, knobs, waveform
from openem.grid import ABSORBING, Axis, Grid, unravel_cells
from openem.model import AbsorberSlab, TensorEps
from openem.scene._util import E_KEYS
from openem.scene.kinds import name_of
from openem.scene.unread import note
from openem.units import UM

if TYPE_CHECKING:
    import tidy3d as td

def boundary_types(sim: td.Simulation) -> list[tuple[str, str]]:
    """The boundary type names of each axis, as (low end, high end).

    The ``bloch_vec`` of a ``BlochBoundary`` is extracted and checked separately by
    :func:`bloch_vector`. For non-zero k the solver takes the complex-field path rather than
    failing closed.
    """
    return [
        (type(getattr(sim.boundary_spec, ax).minus).__name__,
         type(getattr(sim.boundary_spec, ax).plus).__name__)
        for ax in "xyz"
    ]


def bloch_vector(sim: td.Simulation) -> tuple[float, float, float]:
    """The Bloch wave vector of each axis, in Tidy3D's ``bloch_vec`` convention with units of 2*pi/L.

    A non-Bloch axis gets 0. Both ends must be a ``BlochBoundary`` with the same ``bloch_vec``:
    "phase on one end but not the other" has no physical meaning, and silently taking one of them
    would produce a solution at the wrong k point.
    """
    out = []
    for ax in "xyz":
        edge = getattr(sim.boundary_spec, ax)
        ks = [float(side.bloch_vec)
              for side in (edge.minus, edge.plus)
              if type(side).__name__ == "BlochBoundary"]
        if not ks:
            out.append(0.0)
            continue
        if len(ks) != 2 or ks[0] != ks[1]:
            raise NotImplementedError(
                f"the two BlochBoundary ends of axis {ax} disagree (bloch_vec={ks}); the phase of "
                "the periodic wraparound must be unique")
        out.append(ks[0])
    return tuple(out)


def _boundary(sim: td.Simulation, ax: int, side: str):
    """The tidy3d boundary object at the ``side`` end (``"lo"`` or ``"hi"``) of axis ``ax``."""
    edge = getattr(sim.boundary_spec, "xyz"[ax])
    return edge.minus if side == "lo" else edge.plus


def _pml_params(sim: td.Simulation, ax: int, side: str) -> cpml.PMLParams | None:
    """The PML parameters of that end; None when it is not a PML."""
    b = _boundary(sim, ax, side)
    if type(b).__name__ not in ("PML", "StablePML", "Absorber"):
        return None
    p = b.parameters
    # The `AbsorberParams` of an `Absorber` have the three sigma_* fields only: it stretches no
    # coordinate and does not go through the CPML recursion. Its loss is that of
    # :func:`_absorber_loss`; the kappa and alpha given here are never used.
    if not hasattr(p, "kappa_min"):
        return cpml.PMLParams(
            num_layers=b.num_layers,
            sigma_min=p.sigma_min,
            sigma_max=p.sigma_max,
            sigma_order=p.sigma_order,
            kappa_min=1.0,
            kappa_max=1.0,
            kappa_order=1,
            alpha_min=0.0,
            alpha_max=0.0,
            alpha_order=1,
        )
    return cpml.PMLParams(
        num_layers=b.num_layers,
        sigma_min=p.sigma_min,
        sigma_max=p.sigma_max,
        sigma_order=p.sigma_order,
        kappa_min=p.kappa_min,
        kappa_max=p.kappa_max,
        kappa_order=p.kappa_order,
        alpha_min=p.alpha_min,
        alpha_max=p.alpha_max,
        alpha_order=p.alpha_order,
    )


def _avg_speed(eps: np.ndarray, ax: int, side: str, n_layers: int) -> float:
    """Mean wave speed inside the PML relative to c0, i.e. 1/n."""
    sl = [slice(None)] * 3
    sl[ax] = slice(0, n_layers) if side == "lo" else slice(-n_layers, None)
    return float(1.0 / np.sqrt(np.mean(eps[tuple(sl)])))


def _mean_mu(magnets, shape: tuple, ax: int, side: str, n_layers: int) -> float:
    """Mean relative permeability inside the PML, over the three components of H."""
    layer = unravel_cells(magnets.cell, shape)[ax]
    inside = layer < n_layers if side == "lo" else layer >= shape[ax] - n_layers
    return 1.0 + float(np.sum(magnets.mu[inside] - 1.0)) / (3 * n_layers * np.prod(shape) / shape[ax])


#: The boundary topologies the kernel actually implements. Each axis is either periodic or
#: absorbing, and the two ends must agree.
PERIODIC = ("Periodic", "BlochBoundary")


def refuse_unsupported_topology(grid: Grid) -> None:
    """Fail closed on any boundary topology the kernel cannot support.

    Each axis must be entirely periodic, or any combination of absorbing, PEC and PMC walls.
    ``kernels/yee.cu`` handles periodic and absorbing alike (a periodic axis simply fills its CPML
    coefficients with identity values), and PEC or PMC walls go through the index tables and masks
    (index_tables in grid.py). Periodic at one end and absorbing at the other is not implemented.

    The trap this comes from: an early kernel applied the PML only to z and hardcoded x and y as
    periodic, while `Scene` dutifully recorded PML on all six faces and computed the x and y
    coefficients too. Those were then silently discarded, the wave wrapped around through x and y,
    the field never decayed, and nothing raised anything.
    """
    # The test is by **category**, not by type name: PML at one end and Absorber at the other are
    # differently named but both absorbing, with identical index tables and masks, which is legal.
    # (Tidy3D itself rejects a PML plus Periodic mixture on the Boundary, so that never reaches
    # here.)
    # A PEC wall shares the masks of an absorbing end: at the low end pec[i=0]=0 pins tangential E
    # to zero (a PML is closed off by PEC anyway), and at the high end tangential E falls on edge n,
    # which is not stored, with mnx[n-1]=0. index_tables, the ghost convention
    # (GHOST_BY_BOUNDARY["PECBoundary"]=1) and _pml_params (which returns None and builds no psi)
    # are all already in place, so any axis combining absorbing and PEC ends is admitted directly.
    # A PMC wall works, but the high end carries a half-cell geometric error (measured; see
    # tests/test_pmc.py):
    #   the low wall is exact, since mpv[0]=-1 makes H(-1/2) = -H(+1/2) and H=0 lands exactly on
    #     node 0;
    #   the high wall is pulled in by dl/2, because tangential E on the wall is a **free** degree of
    #     freedom yet is not stored (drop-last), so all that can be done is to force the difference
    #     in the H update to zero, which puts dE_t/dn = 0 at the last H node z_{n-1/2} rather than
    #     at the wall, z_n.
    # The test: the |Ex|/max of the last point of a standing wave hits cos(pi/N) at both N=40 and
    # N=80, i.e. the wall pulled in by half a cell, and rules out cos(2*pi/N), the wall at its
    # nominal position. The consequence is an O(dl) geometric error: a PEC-plus-PMC cavity is
    # effectively dl/2 short. The grids of openem.em therefore put the wall in the middle of the last
    # cell (openem.em.grid.up_to_a_magnetic_wall); those of Tidy3D end on the wall. Fixing it there
    # needs one more stored column of tangential E at node n on that axis, or a special case in the
    # kernel.
    wall_ok = (*ABSORBING, "PECBoundary", "PMCBoundary", "ABCBoundary", "ModeABCBoundary")
    bad = []
    for ax, a in zip("xyz", grid.axes):
        ends = (a.boundary_lo, a.boundary_hi)
        if all(e in PERIODIC for e in ends) or all(e in wall_ok for e in ends):
            continue
        bad.append(f"axis {ax} is {a.boundary_lo} / {a.boundary_hi}")
    if bad:
        raise NotImplementedError(
            "unsupported boundary topology: " + "; ".join(bad)
            + f". Each axis must be periodic ({'/'.join(PERIODIC)}), or a combination of "
            f"absorbing sides and PEC/PMC walls ({'/'.join(wall_ok)})"
        )


#: Former name.
refuse_unsupported = refuse_unsupported_topology



def _joined(sim: td.Simulation, bnd) -> list[bool]:
    """The axes whose two PMLs are joined behind the layers (:attr:`openem.grid.Axis.joined`): those
    along which a plane wave is the same everywhere, because it travels across them. A PML does not act
    on such a wave at all. An absorber of growing loss does, so it ends on a conductor as it always did."""
    out = [False] * 3
    for src in sim.sources:
        if type(src).__name__ != "PlaneWave" or float(src.angle_theta) != 0.0:
            continue
        normal = [i for i, s in enumerate(src.size) if s == 0][0]
        for ax in range(3):
            out[ax] |= ax != normal and all(b in ("PML", "StablePML") for b in bnd[ax])
    return out


def build_grid(sim: td.Simulation) -> Grid:
    """``sim.grid.boundaries`` -> :class:`~openem.grid.Grid`, converting units to metres on the way.

    Raises:
        AssertionError: the cell count we derive disagrees with ``sim.grid.num_cells``, which means
            Tidy3D's grid convention has been misunderstood and we must not continue.
    """
    b = sim.grid.boundaries
    bnd = boundary_types(sim)
    flat = [float(s) == 0.0 for s in sim.size]      # in Tidy3D only size=0 marks a flat 2D axis
    joined = _joined(sim, bnd)
    grid = Grid(
        x=Axis(np.asarray(b.x, dtype=np.float64) * UM, *bnd[0], flat=flat[0], joined=joined[0]),
        y=Axis(np.asarray(b.y, dtype=np.float64) * UM, *bnd[1], flat=flat[1], joined=joined[1]),
        z=Axis(np.asarray(b.z, dtype=np.float64) * UM, *bnd[2], flat=flat[2], joined=joined[2]),
    )
    refuse_unsupported_topology(grid)
    if tuple(grid.shape) != tuple(sim.grid.num_cells):
        raise AssertionError(
            f"cell count mismatch: computed {grid.shape} locally, tidy3d reports {tuple(sim.grid.num_cells)}"
        )
    return grid


def _is_absorber(sim: td.Simulation, ax: int, side: str) -> bool:
    return type(_boundary(sim, ax, side)).__name__ == "Absorber"


def _faces(sim: td.Simulation, grid: Grid, want: str):
    """Yield the absorbing faces one at a time as ``(ax, side, params, dl)``, ordered by axis and
    then lo before hi.

    ``want="psi"`` yields the psi-PML faces (PML and StablePML; an Absorber does not count);
    ``want="absorber"`` yields the Absorber faces, raising ValueError when the layer count exceeds
    the total number of cells on that axis.
    ``dl`` is the size of the cells of the layers, which is the same for all at one end.
    """
    for ax in range(3):
        axis = grid.axes[ax]
        for side in ("lo", "hi"):
            params = _pml_params(sim, ax, side)
            if params is None or _is_absorber(sim, ax, side) != (want == "absorber"):
                continue
            if want == "absorber" and int(params.num_layers) > axis.n:
                raise ValueError(
                    f"axis {'xyz'[ax]}, {side} end: the Absorber has "
                    f"{int(params.num_layers)} layers, more than the {axis.n} cells on that axis")
            dl = float(axis.dl[0] if side == "lo" else axis.dl[-1])
            yield ax, side, params, dl


def _absorber_loss(sim: td.Simulation, grid: Grid):
    """The loss per time step in every ``Absorber`` layer, one face at a time:
    ``(axis, first cell, {"E_along", "E_across", "H_along", "H_across": (num_layers,)})``, for the
    components along the axis of the face and across it.

    Tidy3D documents its absorber as layers of gradually increasing conductivity in front of a
    perfect conductor, with ``sigma_max`` in units of ``2 eps0 / dt`` and a profile of the order
    ``sigma_order``. It does not say how the thickness enters, whether H decays as well, or where
    in a cell the profile is taken. These three come from the archived reflection of a silicon
    waveguide, 14 spectra of complex amplitudes with 10 to 100 layers and 10 to 30 cells per
    wavelength (tests/test_absorber.py): with

        loss(s) = 2 sigma_max s^sigma_order / num_layers

    for E and for H, in units of the inverse time step and whatever the medium, the tangential E
    half a cell deeper than its own position and the tangential H half a cell less deep, 13 of them
    are met within 2 dB, and no number is adjusted. In vacuum E and H then decay alike, so the
    layer is matched; in a medium it is not, and the reflection depends on how slowly the loss
    sets in. The archived spectra are those of the upper end of an axis; the lower end is taken as
    its mirror image.
    """
    for ax, side, params, _dl in _faces(sim, grid, "absorber"):
        if params.sigma_min:
            raise NotImplementedError(
                f"an Absorber with sigma_min={params.sigma_min}: only a loss that starts from 0 is "
                "offered; set sigma_min=0")
        n = int(params.num_layers)
        edge = np.arange(n, dtype=np.float64) if side == "hi" else np.arange(n, 0.0, -1.0)
        centre = edge + (0.5 if side == "hi" else -0.5)

        def loss(depth):
            return 2.0 * params.sigma_max / n * (depth / n) ** params.sigma_order

        yield ax, 0 if side == "lo" else grid.axes[ax].n - n, {
            "E_across": loss(edge + 0.5), "E_along": loss(centre),
            "H_across": loss(centre - 0.5), "H_along": loss(edge)}


def _matched_loss(sim: td.Simulation, grid: Grid, eps_normal: np.ndarray, magnets=None):
    """The same for the ``loss`` of a perfectly matched layer (:class:`openem.em.PML`): the loss per time
    step rises linearly to ``loss * speed * dt / dl``, for E and for H at their own places. In a medium
    both decay alike, so that nothing is reflected where it sets in."""
    for ax, side, params, dl in _faces(sim, grid, "psi"):
        if not (top := getattr(_boundary(sim, ax, side), "loss", 0.0)):
            continue
        n = int(params.num_layers)
        top *= _speed(eps_normal, grid, ax, side, n, magnets) * cpml.C_0 * float(sim.dt) / dl
        edge = np.arange(n, dtype=np.float64) if side == "hi" else np.arange(n, 0.0, -1.0)
        centre = edge + (0.5 if side == "hi" else -0.5)
        yield ax, 0 if side == "lo" else grid.axes[ax].n - n, {
            "E_across": top * edge / n, "E_along": top * centre / n,
            "H_across": top * centre / n, "H_along": top * edge / n}


def lossy_layers(sim: td.Simulation, grid: Grid) -> list[tuple[int, int, int]]:
    """The layers that damp the fields by a conductivity, as ``(axis, first cell, last cell + 1)``: every
    ``Absorber``, and a perfectly matched layer with a ``loss``."""
    found = [*_faces(sim, grid, "absorber"),
             *(f for f in _faces(sim, grid, "psi") if getattr(_boundary(sim, *f[:2]), "loss", 0.0))]
    return [(ax, 0, int(p.num_layers)) if side == "lo" else
            (ax, grid.axes[ax].n - int(p.num_layers), grid.axes[ax].n) for ax, side, p, _dl in found]


def fold_absorber_sigma(sim: td.Simulation, grid: Grid, sigma: dict, eps: dict, magnets=None) -> dict:
    """Add the electric loss of the layers (:func:`_absorber_loss`, :func:`_matched_loss`) to the
    conductivity arrays of the three E components, in S/m, and return the same dict.

    As a conductivity it goes through the update coefficients of every cell with the permittivity
    of that cell, and through the implicit coupling in cells with poles, so it is stable everywhere.
    """
    for losses, matched in ((_absorber_loss(sim, grid), False),
                            (_matched_loss(sim, grid, eps["ez"], magnets), True)):
        for ax, g0, loss in losses:
            n = loss["E_along"].size
            shape = [1, 1, 1]
            shape[ax] = n
            sl = [slice(None)] * 3
            sl[ax] = slice(g0, g0 + n)
            for c, key in enumerate(E_KEYS):
                if sigma[key] is None:
                    sigma[key] = np.zeros(grid.shape, dtype=np.float64)
                part = loss["E_along" if c == ax else "E_across"].reshape(shape)
                if matched:
                    part = part * eps[key][tuple(sl)]
                sigma[key][tuple(sl)] += part * cpml.EPSILON_0 / float(sim.dt)
    return sigma


def fold_absorber_tensor(sim: td.Simulation, grid: Grid, tensor: TensorEps | None, eps_normal: np.ndarray,
                         magnets=None) -> TensorEps | None:
    """The cells of fully anisotropic media with the electric loss of the layers they lie in: for
    ``Absorber`` the same in every direction, so it goes on the diagonal of the conductivity, for a
    matched layer in the proportions of the permittivity."""
    if tensor is None or not tensor.n_entry:
        return tensor
    at, added = unravel_cells(tensor.cell, grid.shape), np.zeros_like(tensor.sigma)
    for losses, like in ((_absorber_loss(sim, grid), np.eye(3)),
                         (_matched_loss(sim, grid, eps_normal, magnets), tensor.eps)):
        extra = np.zeros(tensor.n_entry)
        for ax, g0, loss in losses:
            layer = at[ax] - g0
            inside = (layer >= 0) & (layer < loss["E_along"].size)
            layer = layer[inside]
            extra[inside] += np.where(tensor.comp[inside] == ax, loss["E_along"][layer],
                                      loss["E_across"][layer])
        added += (extra * cpml.EPSILON_0 / float(sim.dt))[:, None, None] * like
    return replace(tensor, sigma=tensor.sigma + added) if added.any() else tensor


def absorber_slabs(sim: td.Simulation, grid: Grid, eps_normal: np.ndarray,
                   magnets=None) -> list[AbsorberSlab]:
    """The magnetic loss of the layers (:func:`_absorber_loss`, :func:`_matched_loss`) as the factor
    that H is multiplied by in every step."""
    return [AbsorberSlab(axis=ax, g0=g0, decay_int=np.exp(-loss["H_along"]),
                         decay_half=np.exp(-loss["H_across"]), magnetic=True)
            for losses in (_absorber_loss(sim, grid), _matched_loss(sim, grid, eps_normal, magnets))
            for ax, g0, loss in losses]


#: The CFS alpha coefficient injected into the psi recursion when the PML band contains cells with
#: ADE poles. Dimensionless: ``alpha(layer) = coeff * avg_speed/(eta0*dl) * step``.
#:
#: **Why it is injected**: a CPML psi recursion with alpha=0 diverges at the **scheme level** over a
#: long run against ADE poles in the same cells. A term-by-term whole-domain CPU replay of one case
#: (identical trajectories in fp32 and fp64) measured exponential growth of about 6.7e-4 per step,
#: with the mode sitting on the silicon rows inside the x PML band at an oscillation frequency of
#: omega*dt about 0.0084. That is one seventh of the working band at 0.059, exactly the
#: pathological region where 1/s(omega -> 0) -> 0 at alpha=0, and removing the pole entries inside
#: the PML band made it entirely stable. Sweeping the pole damping gamma from 0 to 1e-2 barely
#: changed the growth rate, because the low-frequency region uses the **quasi-static** response of
#: the pole rather than its resonance, and kappa identically 1 did not help either. A CFS alpha
#: clamps the low-frequency stretch to a finite real number (s -> kappa + sigma/alpha).
#:
#: **Magnitude**: 0.05 gives alpha_max about 3.7e3 S/m on that grid, screening omega below
#: alpha/eps0 = 4.2e14 rad/s (omega*dt about 0.02, a factor of 2.4 above the diverging mode at
#: 0.0084). At the lower edge of the working band alpha/(omega*eps0) is at most 0.35, and since it
#: grows as step to the first power it only acts deep in the layer, perturbing the in-band
#: absorption by a few percent, with the residual PML reflection still far below any observable
#: tolerance. Both 0.05 and 0.9 were entirely stable over an 18k-step replay, more than an order of
#: magnitude of margin.
#:
#: **Gating**: injected only into a face whose layer band genuinely contains pole cells and whose
#: user-supplied alpha_max is 0. A non-dispersive scene, a scene whose poles stay out of the PML,
#: and any face where the user gave an explicit CFS are all bitwise unchanged.
#: ``OPENEM_PML_DISP_ALPHA`` overrides it; setting 0 restores the old behaviour.
PML_DISP_ALPHA = 0.05

#: The largest CFS alpha that is injected, in units of the angular frequency of the source times the
#: vacuum permittivity.
#:
#: The alpha above grows as the cells shrink, and an alpha that is not small against omega*eps0 takes
#: the absorption away: in front of a grating on very fine cells, where it came to 1.9 of these units, the
#: reflected surface wave made a ripple of 0.12 in the field, and one of 0.01 without the alpha. Up to 60
#: cells per wavelength in the medium the limit is not reached, and the layer is what it is without it.
PML_DISP_ALPHA_MOST = 0.5


def _pml_disp_alpha() -> float:
    return float(knobs.env("PML_DISP_ALPHA"))     # default registered in knobs.KNOBS, equal to PML_DISP_ALPHA (locked by tests/test_knobs_scene.py)


def _source_omega(sim: td.Simulation) -> float | None:
    """The angular frequency of the source, the lowest one where there are several; None without any."""
    if not sim.sources:
        return None
    return 2.0 * np.pi * min(waveform.central_frequency(s.source_time) for s in sim.sources)


def _band_has_poles(poled: np.ndarray | None, grid: Grid, ax: int,
                    side: str, n_layers: int) -> bool:
    """Whether the layer band of this PML face contains any cell carrying poles."""
    if poled is None or n_layers <= 0:
        return False
    along = np.moveaxis(poled.reshape(grid.shape), ax, 0)
    return bool((along[:n_layers] if side == "lo" else along[-n_layers:]).any())


def _speed(eps_normal: np.ndarray, grid: Grid, ax: int, side: str, n_layers: int, magnets=None) -> float:
    """The mean speed of the wave in the layers over that in vacuum (:func:`_avg_speed`), in media with a
    permeability too."""
    speed = _avg_speed(eps_normal, ax, side, n_layers)
    if magnets is not None and n_layers:
        speed /= np.sqrt(_mean_mu(magnets, grid.shape, ax, side, n_layers))
    return speed


def _by_hand(edge) -> bool:
    """Whether the layers have a ``sigma_max`` of the user's own."""
    return edge.parameters.sigma_max != type(edge)().parameters.sigma_max


def build_pml(
    sim: td.Simulation, grid: Grid, eps_normal: np.ndarray,
    poled: np.ndarray | None = None, magnets=None,
) -> dict[tuple[int, str], cpml.PMLCoeffs]:
    """Recursion coefficients for each psi-PML face.

    ``poled`` says of every cell, by its flat index, whether any component carries ADE poles
    (Dispersion together with DispersionMix). A psi-PML face whose layer band contains pole cells
    and whose user alpha_max is 0 gets a CFS alpha injected (:data:`PML_DISP_ALPHA`, the fix for
    the scheme-level instability, at most :data:`PML_DISP_ALPHA_MOST`); every other face has what
    :func:`openem.cpml.build` gives. ``magnets`` are the H components in media with a permeability
    (:class:`openem.model.Permeability`), which slow the wave down as the permittivity does.

    ``dl`` is the representative step at that end (see :func:`_faces`).

    **Absorber faces are not handled here**: an Absorber is a graded lossy medium rather than a
    coordinate stretch, and its sigma is folded into the E update coefficients by
    :func:`fold_absorber_sigma`.
    """
    pml: dict[tuple[int, str], cpml.PMLCoeffs] = {}
    omega = _source_omega(sim)
    for ax, side, params, dl in _faces(sim, grid, "psi"):
        speed = _speed(eps_normal, grid, ax, side, params.num_layers, magnets)
        edge = _boundary(sim, ax, side)
        stable = name_of(edge) == "StablePML"
        of_sigma, of_alpha = cpml.units(params, dl, float(sim.dt), speed, omega, stable)
        if of_sigma < 2.0 * cpml.EPSILON_0 / float(sim.dt) and _by_hand(edge):
            note(f"the sigma_max={params.sigma_max:g} of a {name_of(edge)} is taken as "
                 f"{params.sigma_max * of_sigma * float(sim.dt) / 2.0 / cpml.EPSILON_0:.3g}: " + (
                     "these layers are weaker than those of a PML, which keeps them stable "
                     "(openem.cpml.LOSS_STABLE)" if stable else
                     "behind cells this much larger than the smallest of the grid more of it would reflect "
                     "(openem.cpml.LOSS_MOST)"))
        acoef = _pml_disp_alpha()
        if omega is not None:                                      # PML_DISP_ALPHA_MOST, in units of acoef
            acoef = min(acoef, PML_DISP_ALPHA_MOST * omega * dl / (cpml.C_0 * speed))
        if (acoef != 0.0 and params.alpha_max == 0.0 and params.alpha_min == 0.0
                and _band_has_poles(poled, grid, ax, side,
                                    params.num_layers)):
            # Pole cells inside the band, so inject a CFS alpha; this is the scheme-level
            # instability between an alpha=0 psi recursion and the ADE
            params = replace(params, alpha_max=acoef, alpha_order=1)
            of_alpha = speed / (cpml.ETA_0 * dl)
        pml[(ax, side)] = cpml.graded(params, side, float(sim.dt), of_sigma, of_alpha)  # type: ignore
    return pml


#: How far the poles of dispersive media are moved to the left inside a psi-PML band, at the outer
#: end of the layer, in units of the angular frequency of the source. It grows from the interface
#: outwards as step cubed, like the sigma profile.
#:
#: **Why it is there**: without it a wave guided along the layer grows slowly in a long run, with
#: the CFS alpha as well. Guides of silicon, silicon nitride and amorphous silicon in oxide gain
#: about a factor of ten every 6,000 steps.
#:
#: **Why every pole is moved by the same amount**: the medium of the layer is then the medium
#: outside it at a slightly complex frequency, eps(j omega + shift), so the two differ by the shift
#: times the slope of eps and next to nothing is reflected. Moving each pole by a share of its own
#: frequency instead takes apart fits whose poles nearly cancel: one of them reflected 1.7e-3 of
#: the power. A conductivity in such a cell is a pole at zero and moves as well
#: (:func:`openem.scene.dispersion._with_conduction`).
#:
#: **Why not in metals**, media with a negative permittivity at that frequency and at a quarter of it
#: (:func:`openem.scene.dispersion._metal_cells`): the waves on a thin film
#: of metal carry their energy against their phase above a certain frequency, and such a wave grows in a
#: stretched layer (E. Becache, S. Fauqueux, P. Joly, J. Comput. Phys. 188, 399 (2003)). Moved poles make
#: it worse. A film of 12 nm between dielectrics, with 1 nm cells, grew e-fold in 2,100 steps with a
#: shift of 0.01, in 860 with 0.03 and in 480 with 0.1; with none its energy swelled a thousandfold in the
#: layers and left, and it grew without end only where the two layers were close enough to send the wave back
#: and forth. Blocks of gold and silver, half spaces and strips of
#: a Drude metal and a sheet of graphene were quiet for 60,000 steps without it. A medium that is
#: negative only above a resonance, or whose band lies around its plasma frequency with the middle above
#: it, is moved: slabs of both grew without it and were quiet with it. Films of one cell grow in both ways.
#:
#: **Gating**: no dispersion, no psi-PML face, poles outside the band, or the environment variable
#: set to 0, all leave everything bitwise unchanged. Absorber faces do not count as a band; they
#: have their own decaying-frame consistency mechanism (see kernels/absorber.cu).
#: ``OPENEM_PML_POLE_DAMP`` overrides it.
PML_POLE_DAMP = 0.1


def _pml_pole_damp() -> float:
    return float(knobs.env("PML_POLE_DAMP"))      # default registered in knobs.KNOBS, equal to PML_POLE_DAMP


def _pml_depth_profiles(sim: td.Simulation, grid: Grid) -> list[np.ndarray] | None:
    """Normalized depth profile of the psi-PML on each axis, zero outside the band and ignoring
    Absorber faces. None when there is none at all.
    """
    prof = [np.zeros(n_ax) for n_ax in grid.shape]
    any_face = False
    for ax, side, params, _dl in _faces(sim, grid, "psi"):
        n_ax, v = grid.shape[ax], prof[ax]
        m = min(int(params.num_layers), n_ax)
        if m <= 0:
            continue
        any_face = True
        i = np.arange(m, dtype=np.float64)
        if side == "lo":
            v[:m] = np.maximum(v[:m], (m - i) / m)
        else:
            v[n_ax - m:] = np.maximum(v[n_ax - m:], (i + 1) / m)
    return prof if any_face else None


class PoleDamping(NamedTuple):
    """How far the poles of every cell are moved (:data:`PML_POLE_DAMP`).

    ``level`` is ``(ncell,)``, a small integer by flat cell index, 0 outside every psi-PML band;
    ``shift`` holds the distance of each level in rad/s, with ``shift[0] == 0``. There are few
    levels, so the damped coefficients are worked out once per level and pole. ``omega`` is the
    angular frequency that the distance is a share of.
    """

    level: np.ndarray
    shift: np.ndarray
    omega: float


def pole_damping(sim: td.Simulation, grid: Grid) -> PoleDamping | None:
    """The depth-graded damping of the poles inside a psi-PML band; None when it is switched off, no
    face is a psi-PML or there is no source. With several sources the lowest frequency counts."""
    rel = _pml_pole_damp()
    omega = _source_omega(sim)
    prof = _pml_depth_profiles(sim, grid) if rel != 0.0 and omega is not None else None
    if prof is None:
        return None
    # A cell is as deep as on the axis where it is deepest; the ranks of the depths compare alike
    depths = np.unique(np.concatenate([[0.0], *prof]))
    x, y, z = (np.searchsorted(depths, p).astype(np.uint16) for p in prof)
    level = np.maximum(np.maximum(x[:, None, None], y[None, :, None]), z[None, None, :])
    return PoleDamping(level.ravel(), rel * omega * depths ** 3, omega)


def damped_poles(am1: np.ndarray, shift: np.ndarray, dt: float) -> tuple[np.ndarray, ...]:
    """Poles whose real part is lowered by ``shift``, rad/s: the new ``A-1``, and ``u`` and ``v`` with
    which ``B`` becomes ``B*u/v``. The arguments broadcast; a shift of 0 leaves a pole as it is.

    ``(A-1, B)`` is modified directly in the discrete domain:
      q = (2/dt) * am1/(am1+2), the inverse of the trapezoidal map; q' = q - shift;
      am1' = (1 + q'*dt/2)/(1 - q'*dt/2) - 1; b' = b * (1 - q*dt/2)/(1 - q'*dt/2).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (2.0 / dt) * am1 / (am1 + 2.0)
        q2 = q - shift
        u = 1.0 - q * dt / 2.0
        v = 1.0 - q2 * dt / 2.0
        new = (1.0 + q2 * dt / 2.0) / v - 1.0
    # The inverse map is ill-conditioned when A is near -1 (omega*dt approaching pi), so that pole
    # is left untouched, failing closed to the old behaviour rather than writing an untrustworthy
    # coefficient
    ok = (shift > 0.0) & np.isfinite(new) & np.isfinite(u) & np.isfinite(v)
    return np.where(ok, new, am1), np.where(ok, u, 1.0), np.where(ok, v, 1.0)

