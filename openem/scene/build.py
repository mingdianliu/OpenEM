# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Assemble media, boundaries, sources and monitors into one :class:`Scene`.

This module only does the assembly; the conventions and the fail-closed checks of each kind of
physics live in their own modules.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from openem import normalize, tilted
from openem.grid import unravel_cells
from openem.model import Scene
from openem.scene import (
    boundaries, conformal, dispersion, ends, gyrotropy, magnetic, media, mirror, modulation,
    monitors, nonlinear, oneway, permeability, ports, sources, surface, tensors, thin, unread,
    wavespeed, wideband,
)
from openem.scene._util import E_KEYS
from openem.scene.kinds import is_own
from openem.scene.poles import any_dispersive

if TYPE_CHECKING:
    import tidy3d as td


def _inside_tfsf_box(ii, jj, kk, t) -> np.ndarray:
    """Per-cell test of whether a cell sits at least 2 cells inside the TFSF box (clear of the
    correction band on the box faces); a bool array. An axis along which the box has no sides
    does not count."""
    inside = np.ones(np.shape(ii), dtype=bool)
    for q, at in enumerate((ii, jj, kk)):
        if q not in t.open_axes:
            inside &= (at >= t.box_lo[q] + 2) & (at <= t.box_hi[q] - 3)
    return inside


def _check_pec_placement(pec, shape, srcs) -> None:
    """Fail closed on every PEC placement whose convention is not settled, or where an error would
    be hidden silently.

    - **An injection plane crossing PEC cells** (plane-wave or mode source): the injection on those
      cells is quietly swallowed by cb=0, and the reference implementation's behavior for such a
      placement has never been verified.
    - **TFSF**: the PEC has to sit at least 2 cells inside the box, or to be a layer across the whole
      domain that the column of cells of the incident wave has as well. Any other PEC outside the
      box (the scattered-field region) is physically wrong to begin with, since what it constrains
      should be the total field and not the scattered field; a PEC touching the box faces or the box columns
      makes the ε uniformity check read values the mask had already scrubbed to 1.0 and pass
      silently.
    - **PermittivityMonitor**: the ε of masked cells has been refilled with 1.0, so reporting it
      would mislead.
    """
    cells = np.unique(np.concatenate([pec[k] for k in ("ex", "ey", "ez")]))
    if cells.size == 0:
        return
    ii, jj, kk = unravel_cells(cells, shape)
    for src in srcs.planes:
        if np.any(kk == src.plane_index):
            raise NotImplementedError(
                f"the injection plane k={src.plane_index} of a plane-wave source crosses PEC "
                "cells; the convention is not settled")
    for m in srcs.mode_srcs:
        n_hit = int(np.count_nonzero((ii, jj, kk)[m.axis] == m.plane_index))
        if n_hit:
            # Let through since 2026-09-04 (FieldProjections: the mode source plane crosses a PEC
            # screen). PEC cells have ca=cb=0 so the injection is swallowed, but the mode profile
            # itself is ≈0 inside PEC (the mode solver treats PEC as a boundary too), so what gets
            # swallowed was zero anyway. The remaining risk is a half-cell error in the first cell
            # against the PEC face, the same order as the accuracy concession staircased PEC
            # already makes.
            print(f"[openem] the injection plane {'xyz'[m.axis]}={m.plane_index} of a mode source crosses "
                  f"{n_hit} PEC cells; injection on PEC cells is ignored as E≡0")
    for t in srcs.tfsf_srcs:
        if t.column is not None and t.column.held is not None:
            continue                       # layers that its wave knows (sources._conductors_around)
        inside = _inside_tfsf_box(ii, jj, kk, t)
        if not bool(inside.all()):
            (ilo, jlo, klo), (ihi, jhi, khi) = t.box_lo, t.box_hi
            raise NotImplementedError(
                f"{int((~inside).sum())} PEC cells are not at least 2 cells inside the TFSF box "
                f"(box [{ilo},{ihi}]x[{jlo},{jhi}]x[{klo},{khi}])")
    # PermittivityMonitor coexisting with PEC: the ε array of masked cells is refilled with 1.0
    # (the kernel zeroes them from the pec mask and never looks at ε), and the readout side
    # (nb.backend._perm_data) uses the pec_ex/ey/ez masks of the Scene to restore those cells to
    # tidy3d's convention, constants.pec_val = -1e8 (measured on the client: sampling ε on a PEC
    # cell always gives -1e8, with no intermediate value).


def _check_layers_of_a_box(scene) -> None:
    """Fail closed where a layer of conductor that a TFSF box stands in or on is more than a mask: cut by
    its surface between two grid lines, or with a loss on it. The incoming wave knows neither."""
    for t in scene.tfsf_sources:
        if t.column is None or t.column.held is None:
            continue
        for table, names, what in (
                (scene.conformal, ("edge_cell", "face_cell"), "does not lie on a grid line"),
                (scene.surface_loss, ("cell", "edge_cell"), "has a finite conductivity")):
            for name in names if table is not None else ():
                if not _inside_tfsf_box(*unravel_cells(getattr(table, name), scene.shape), t).all():
                    raise NotImplementedError(
                        f"the surface of a conductor that the TFSF box stands in or on {what}: the "
                        "incoming wave of the box knows perfect conductors with their surface on a "
                        "line of the grid only")


def _check_tensor_placement(tensor, shape, srcs) -> None:
    """Fail closed on every combination of tensor cells with a source whose convention has never
    been settled.

    - **A plane wave crossing tensor cells**: its auxiliary grid knows one permittivity. A mode or
      a beam may cross them: what it adds to E is a current like that of any source, added to the
      curl that a pass-through cell holds before the second tensor pass (kernels/tensor.cu).
    - **TFSF**: the tensor cells (halo included) all have to sit at least 2 cells inside the box,
      since the face correction is multiplied by cb as well and the 1D incident background assumes
      the box shell is a scalar medium. The cells that a slanted surface cuts (``tensor.near``) may come
      up to the faces: what couples to each other only has to hold the same field, the total one.
    """
    ii, jj, kk = unravel_cells(tensor.cell, shape)
    coords = (ii, jj, kk)
    for src in srcs.planes:
        if np.any(coords[src.axis] == src.plane_index):
            raise NotImplementedError(
                f"the injection plane {'xyz'[src.axis]}={src.plane_index} of a plane-wave source "
                "crosses tensor cells; the convention is not settled")
    for t in srcs.tfsf_srcs:
        if tensor.near is not None:
            inside = np.ones(tensor.n_entry, dtype=bool)
            for q, at in enumerate(coords):
                if q not in t.open_axes:
                    inside &= (at >= t.box_lo[q]) & (at <= t.box_hi[q] - (tensor.comp == q))
            if not inside.all():
                raise NotImplementedError(f"{int((~inside).sum())} cells at a slanted surface are not "
                                          "inside the TFSF box")
            continue
        inside = _inside_tfsf_box(ii, jj, kk, t)
        if not bool(inside.all()):
            raise NotImplementedError(
                f"{int((~inside).sum())} tensor cells (halo included) are not at least 2 cells "
                "inside the TFSF box")


class Materials(NamedTuple):
    """What the material side builds. ``pec``, ``disp``, ``disp_mix``, ``mod``, ``tensor`` and
    ``conformal`` are None when the scene has nothing of that kind; ``cut`` is what ``conformal`` was
    made from (:class:`openem.scene.conformal.Cut`)."""

    eps: dict
    sigma: dict
    pec: dict | None
    disp: object
    disp_mix: object
    mod: object
    tensor: object
    conformal: object = None
    cut: object = None


def _materials(sim: td.Simulation, grid) -> Materials:
    """The :class:`Materials` of the material side.

    A dispersive scene takes a different extraction path: eps stores ε_∞ and the poles come out
    separately (scene/dispersion.py). The non-dispersive scene keeps its original path untouched;
    it was verified against 9 reference cases, so swapping the implementation would gain nothing
    and only risk a regression. The kernel side has a single path, locked down by the
    bitwise-identical test in test_dispersion.

    Both are asked for the medium without its fully anisotropic parts and without its conductors.
    A field component then belongs to one of four: a conductor (held at zero), a full tensor
    (:class:`~openem.model.TensorEps`), a slanted dispersive interface
    (:class:`~openem.model.DispersionMix`) or the ordinary update with its poles, whose
    coefficients a modulation may rewrite.
    """
    disp = disp_mix = pec = mod = tensor = conf = None
    # Each of these booleans is computed once: every call has to walk sim.volumetric_structures (a
    # plain tidy3d property that re-converts Medium2D each time)
    has_tensor = media.has_tensor(sim)
    with_pec = media.has_pec(sim)
    plain = media.tensor_free_sim(sim) if has_tensor else sim
    # perfect conductors whose surfaces do not follow the grid, where the simulation asks for
    # their conformal treatment
    cut = conformal.cut(sim) if with_pec and not has_tensor else None
    if any_dispersive(sim):
        eps, sigma, disp, disp_mix = dispersion.build(
            media.pec_free_sim(plain) if with_pec else plain, grid, float(sim.dt))
        if with_pec:
            pec = media.take_conductors(plain, eps, sigma, cut=cut)
            disp, disp_mix = dispersion.without(disp, disp_mix, [pec[k] for k in E_KEYS], grid.shape)
        if disp is not None and not disp.n_entry:
            disp = None                    # poles at 0 only, which went to the conductivity
    else:
        eps, sigma, pec = media.epsilon_and_sigma(plain, cut=cut)
    if cut is not None:
        disp_mix = dispersion.settled(eps, disp_mix)
        conf = cut.table(sim, eps)
        _check_cut_edges(conf, cut.slower, disp, disp_mix)
        for key, (cells, factor) in cut.slower.items():
            for values in (eps[key], sigma[key]):
                if values is not None:
                    values.reshape(-1)[cells] *= factor.astype(values.dtype)
    if has_tensor:
        tensor, disp, disp_mix = media.tensor_entries(sim, grid, eps, sigma, pec, disp, disp_mix)
    if modulation.any_modulated(sim):
        # The modulation rides on ε_∞ in a dispersive medium: what dispersion.build returns is
        # exactly ε_∞ at the three Yee component positions, and ca/cb are recomputed every step by
        # kmod; the recurrence coefficients of the ADE depend only on the pole parameters and dt,
        # are unaffected by the modulation, and stay as they are.
        mod = modulation.build(sim, grid, eps, sigma, pec)
        _check_modulated_cells(mod, disp_mix, tensor, conf)
    if tensors.wanted(sim):
        cut_edges = None if conf is None else SimpleNamespace(comp=conf.edge_comp, cell=conf.edge_cell)
        tensor = tensors.entries(sim, grid, eps, sigma, [disp, disp_mix, mod, cut_edges], pec)
    return Materials(eps, sigma, pec, disp, disp_mix, mod, tensor, conf, cut)


def _stores(sim) -> bool:
    """Whether a lumped element of ``sim`` is more than a resistor."""
    networks = [e.network for e in getattr(sim, "lumped_elements", ()) if hasattr(e, "network")]
    # a network given by its admittance has neither of the two fields, and may hold energy
    return any(getattr(n, "inductance", 0) is not None or getattr(n, "capacitance", 0) is not None
               for n in networks)


def _check_cut_edges(conf, slower, disp, disp_mix) -> None:
    """Fail closed where the surface of a conductor cuts an edge that lies in a dispersive medium:
    the update of such an edge is scaled as a whole, its polarization current with it. The same where
    an edge beside it is made ``slower`` (:attr:`openem.scene.conformal.Cut.slower`)."""
    if conf is None or not conf.n_edge:
        return
    comp = np.concatenate([conf.edge_comp]
                          + [np.full(c.size, E_KEYS.index(k)) for k, (c, _) in slower.items()])
    cell = np.concatenate([conf.edge_cell, *(c for c, _ in slower.values())])
    size = 1 + max([int(cell.max())]
                   + [int(t.cell.max()) for t in (disp, disp_mix) if t is not None and t.n_entry])
    cut = comp.astype(np.int64) * size + cell
    held = [t.comp.astype(np.int64) * size + t.cell for t in (disp, disp_mix) if t is not None]
    if held and np.isin(cut, np.concatenate(held)).any():
        raise NotImplementedError(
            "a conductor with the conformal treatment touches a dispersive medium: not supported "
            "yet. Set the conductors to staircases: Staircasing in SubpixelSpec.pec, and a "
            "SurfaceImpedance without a timestep_reduction in SubpixelSpec.lossy_metal")


def _check_modulated_cells(mod, disp_mix, tensor, conf) -> None:
    """Fail closed where a modulated field component is one whose update is not made from
    ``ca`` and ``cb`` (a slanted dispersive interface, a full tensor or a cell next to one), or one on
    an edge that the surface of a conductor cuts, whose ``cb`` holds the part of the edge outside."""
    cut = None if conf is None or not conf.n_edge else SimpleNamespace(comp=conf.edge_comp, cell=conf.edge_cell)
    size = 1 + max([int(mod.cell.max())] + [int(t.cell.max()) for t in (disp_mix, tensor, cut)
                                            if t is not None and t.cell.size])
    here = mod.comp.astype(np.int64) * size + mod.cell
    for table, what in ((cut, "on a surface of a conductor that cuts the cells (the conformal treatment)"),
                        (disp_mix, "on a slanted interface of a dispersive medium (switch the "
                                   "subpixel averaging of dielectrics off)"),
                        (tensor, "in or right beside a fully anisotropic medium")):
        if table is not None and np.isin(here, table.comp.astype(np.int64) * size + table.cell).any():
            raise NotImplementedError(f"modulated cells {what} are not supported yet")


def _poled_cells(disp, disp_mix, shape) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Which cells carry poles, by flat cell index: per component, ``(3, ncell)``, and on any
    component, ``(ncell,)``; both None when no cell does.

    - per component, without the mixed cells: the σ at the source plane decides whether the
      incident-wave impedance is complex, and a plane wave looks it up on its own polarization
      component (an anisotropic medium differs component by component);
    - on any component, mixed cells included: used by the TFSF box shell check, and by the PML
      faces, which need a CFS α injected when there are poles in their band
      (boundaries.PML_DISP_ALPHA).
    """
    if disp is None:
        return None, None
    per_comp = np.zeros((3, int(np.prod(shape))), dtype=bool)
    per_comp[disp.comp, disp.cell] = True
    on_any = per_comp.any(axis=0)
    if disp_mix is not None:
        on_any[disp_mix.cell] = True
    return per_comp, on_any


def _check_placements(sim, grid, mats: Materials, srcs) -> None:
    """Fail closed on every placement of the PEC mask, modulated cells or tensor cells against
    sources whose convention has never been settled."""
    if mats.pec is not None:
        _check_pec_placement(mats.pec, grid.shape, srcs)
    if mats.mod is not None:
        modulation.check_placement(mats.mod, grid.shape, srcs)
    if mats.tensor is not None and mats.tensor.n_entry:
        _check_tensor_placement(mats.tensor, grid.shape, srcs)


def from_simulation(sim: td.Simulation) -> Scene:
    """Build a Scene from a ``td.Simulation``.

    Symmetry boundaries **run the full domain, with no symmetry reduction**: the client's
    ``sim.grid`` is itself the full-domain grid. Structures given on the upper side of a symmetry
    plane only are reflected (:mod:`openem.scene.mirror`). A localized source has to have its mirror
    images added explicitly; a plane wave does not.

    Raises:
        NotImplementedError: physics that is not supported yet. **Always fail closed**: degrading
            silently would leave later deviations impossible to attribute to anything.
    """
    given = sim
    sim = mirror.complete(media.conducting_sheets(sim))
    sim, magnetic_cells = magnetic.take_out(sim)
    media.refuse_unsupported(sim)
    unread.check(sim)
    wavespeed.check(sim)
    for said in (thin.say(given), ends.say(given)):
        if said:
            warnings.warn(said, stacklevel=2)
    # This has to be aligned explicitly, the default will not do: both directions fail silently.
    # **Set it and do not restore it** (it must not be wrapped in local_subpixel): within one
    # cloud_emulation scope, the readout code that runs after the scene is built (_perm_data in
    # nb.backend, modes.amplitudes, mode_solver_data) calls sim.epsilon and the local ModeSolver
    # directly and relies on this knob still being equal to bool(sim.subpixel). Restoring it to
    # None makes tidy3d follow "use extras if it is there" and go through the C++ engine, which
    # changes the readout convention of a subpixel=False simulation (2026-09-10 review). The
    # cloud_emulation scope restores it for everyone when it ends.
    if not is_own(sim):
        media.set_local_subpixel(bool(sim.subpixel))
    return _build(sim, magnetic_cells)


def _loss_over_the_band(sim: td.Simulation, grid, mats: Materials, port_plan) -> Materials:
    """The materials with the loss tangents that ``sim`` marks held over its band
    (:mod:`openem.scene.wideband`); the ones that came in when it asks for nothing of the kind."""
    if wideband.band(sim) is None:
        return mats
    if mats.disp is not None or mats.mod is not None or mats.tensor is not None:
        raise NotImplementedError(
            "losses that hold over a band (attrs['openem']['loss_band']) together with a "
            "dispersive, time-varying or fully anisotropic medium are not supported yet")
    eps, sigma, disp = wideband.dielectric(
        sim, grid, mats.eps, mats.sigma, mats.pec,
        skip=ports.cells(grid, port_plan) if port_plan is not None else None)
    return mats._replace(eps=eps, sigma=sigma, disp=disp)


def _build(sim: td.Simulation, magnetic_cells: list | None = None) -> Scene:
    grid = boundaries.build_grid(sim)
    plain = _materials(sim, grid)
    port_plan = ports.plan(sim)
    mats = _loss_over_the_band(sim, grid, plain, port_plan)
    eps, sigma = mats.eps, mats.sigma
    magnets, cut = permeability.build(sim, mats.conformal, float(sim.dt))
    magnets, cut = magnetic.without(magnets, magnetic_cells, grid.shape), magnetic.faces(magnetic_cells, cut)
    ferrites = gyrotropy.build(sim, grid)
    gyrotropy.check(sim, grid, ferrites, magnets, cut)
    disp_cells, disp_any = _poled_cells(mats.disp, mats.disp_mix, grid.shape)
    # The absorbing layers are told about the poles of dispersive media, which need a remedy
    # there (boundaries.PML_DISP_ALPHA), but not about the relaxation terms of a loss tangent:
    # those are passive and overdamped, and the remedy would cost the absorption at the low
    # frequencies of a structure that is small against the wavelength.
    pml = boundaries.build_pml(sim, grid, eps["ez"],
                               disp_any if mats.disp is plain.disp else None, magnets)
    srcs = sources.build(sim, grid,
                         sources.MediaTables(eps, sigma, disp_cells, disp_any, mats.disp,
                                             mats.disp_mix, mats.pec),
                         skip=port_plan.skip_sources if port_plan is not None else frozenset(),
                         allow_empty=port_plan is not None and port_plan.drive is not None)
    if port_plan is not None:
        # Lumped ports: a resistor on the cells of every port and a current source on the cells of
        # the driven one. The port source goes first: it is the one the readout normalizes by.
        sigma, port_dipoles = ports.apply(sim, grid, mats, sigma, port_plan)
        srcs.dipoles[:0] = port_dipoles
    # Absorber = a lossy layer with graded conductivity: σ is folded into the E update coefficients.
    #
    # **It must come after the sources.** A source computes the incident-wave impedance from the σ
    # at the source plane, and the sample point is hard-coded at the (0, 0) corner of that plane,
    # which is exactly where the absorber layers of the other two axes sit. Folding first makes the
    # plane wave treat the absorber conductivity as material loss, and the whole field of Metalens
    # came out 81 times too large (measured 2026-09-07). The absorber is a boundary, not a medium,
    # and the source is supposed not to see it.
    sigma = boundaries.fold_absorber_sigma(sim, grid, sigma, eps, magnets)
    tensor = boundaries.fold_absorber_tensor(sim, grid, mats.tensor, eps["ez"], magnets)
    mons = monitors.build(sim, grid)
    _check_placements(sim, grid, mats, srcs)
    one_way, pec = oneway.build(sim, grid, mats.pec, cut)
    if mats.pec is not None or pec:
        nothing = np.zeros(0, np.int64)
        pec = {key: np.union1d(mats.pec[key] if mats.pec is not None else nothing,
                               pec.get(key, nothing)) for key in ("ex", "ey", "ez")}

    scene = Scene(
        grid=grid,
        dt=float(sim.dt),
        absorbers=boundaries.absorber_slabs(sim, grid, eps["ez"], magnets),
        num_time_steps=int(sim.num_time_steps),
        shutoff=float(sim.shutoff),
        symmetry=tuple(int(v) for v in sim.symmetry),
        bloch_k=boundaries.bloch_vector(sim),
        eps_ex=eps["ex"],
        eps_ey=eps["ey"],
        eps_ez=eps["ez"],
        sigma_ex=sigma["ex"],
        sigma_ey=sigma["ey"],
        sigma_ez=sigma["ez"],
        pec_ex=pec.get("ex"),
        pec_ey=pec.get("ey"),
        pec_ez=pec.get("ez"),
        surface_loss=surface.build(sim, grid, mats.pec, mats.cut, mats.conformal),
        conformal=cut,
        permeability=magnets,
        gyrotropy=ferrites,
        dispersion=mats.disp,
        dispersion_mix=mats.disp_mix,
        modulation=mats.mod,
        tensor=tensor,
        pml=pml,
        sources=srcs.planes,
        tfsf_sources=srcs.tfsf_srcs,
        dipoles=srcs.dipoles,
        mode_sources=srcs.mode_srcs,
        tilt=srcs.tilt,
        stores=_stores(sim),
        flux_monitors=mons.flux,
        field_monitors=mons.field,
        field_time_monitors=mons.field_time,
        flux_time_monitors=mons.flux_time,
        mode_time_monitors=mons.mode_time,
        one_way=one_way,
        carrier_time_monitors=mons.carrier_time,
        permittivity_monitors=mons.permittivity,
        projection_monitors=mons.projection,
        box_flux_monitors=mons.box_flux,
        mode_monitors=mons.mode,
    )
    _check_layers_of_a_box(scene)
    permeability.check(sim, scene)
    if scene.tilt is not None:
        tilted.check(scene)
    scene = sources.on_one_scale(sim, scene)
    if nonlinear.any_nonlinear(sim):
        # The one property of a medium that depends on how large the fields are
        scale = normalize.time_scale(scene, sources.norm_source_time(sim, scene), scene.dt,
                                     scene.num_time_steps)
        scene = replace(scene, nonlinear=nonlinear.build(
            sim, grid, 1.0 / scale, mats.pec, mats.disp_mix, mats.tensor, mats.mod))
    return scene


def from_file(path: str) -> Scene:
    """Build a Scene straight from ``simulation.json``.

    Warning:
        A job containing ``CustomMedium`` or ``TriangleMesh`` **must not** use JSON, because JSON
        drops that data silently; those need ``simulation.hdf5.gz``.
    """
    import tidy3d as td

    return from_simulation(td.Simulation.from_file(path))
