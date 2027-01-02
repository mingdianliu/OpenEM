# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""ε, conductivity, and the fail-closed check on material types.

The global subpixel knob and the notebook hook live in :mod:`openem.scene.subpixel` (the functions
are re-exported here under the same names).
"""

from __future__ import annotations

import hashlib
import itertools
import pathlib
from typing import TYPE_CHECKING

import numpy as np

from openem import knobs, waveform
from openem.scene import balls, mirror, poles as _poles
from openem.scene._util import COORD_KEYS, E_KEYS, yee_coords
from openem.scene.boundaries import PERIODIC, boundary_types
from openem.scene.kinds import is_a, is_own, library, name_of, pinned_grid
from openem.scene.unread import note
from openem.scene.cache import atomic_write, cache_root, hash_data_arrays
# ANISOTROPIC / PEC_LIKE / is_pec_like / medium_parts are definitions that depend only on the
# material; they are implemented in poles.py and re-exported here under their old names.
from openem.scene.poles import (  # noqa: F401
    ANISOTROPIC, PEC_LIKE, is_pec_like, medium_parts, sigma_from_eps,
)
# The subpixel knob and the notebook hook live in scene/subpixel.py; this is only a re-export (the
# startup hook .ipython_openem/startup/00-openem.py calls media.install_notebook_staircase).
from openem.scene.subpixel import (  # noqa: F401
    averaging, cloud_emulation, install_notebook_staircase, local_subpixel,
    local_subpixel_switch, require_local_subpixel, set_local_subpixel,
)

if TYPE_CHECKING:
    import tidy3d as td

#: On-disk cache directory for the ε that Tidy3D or its add-on returns (OpenEM's own averaging
#: needs none). Override it with ``OPENEM_EPS_CACHE``; set it to an empty string to turn the cache
#: off (``None``).
#: (``pathlib.Path("")`` used to be ``PosixPath('.')``, so an empty string actually wrote the cache
#: into the current directory.)
#:
#: Why cache at all: subpixel ε goes through ``tidy3d_extras`` as "write a temp file, call C++,
#: read it back" (`TempDir` + `get_material_yee_cpp`), not pure memory. A small box takes 9–18 s,
#: while CavityFOM has 7.9M cells and OptimizedL3 has 53M, and one scene needs 3 calls (6 when
#: lossy). This is the **only** bottleneck when sweeping every case.
_EPS_CACHE_RAW = knobs.env("EPS_CACHE")
# Unset: cache/epsilon next to the repo (the default has to be computed, so KNOBS registers None).
if _EPS_CACHE_RAW is None:
    _EPS_CACHE_RAW = str(cache_root() / "epsilon")
EPS_CACHE_DIR: pathlib.Path | None = pathlib.Path(_EPS_CACHE_RAW) if _EPS_CACHE_RAW else None

def _eps_cache_key(sim: td.Simulation, coord_key: str, freq: float | None) -> str:
    """Only put **things that affect ε** into the key.

    Structures, background medium, subpixel settings, grid boundary coordinates, component and
    frequency, plus the tidy3d version (changing version turns something already verified back into
    an unknown, so the cache must not be reused across versions). The spatial arrays of a structure
    go through :func:`openem.scene.cache.hash_data_arrays` separately, because ``json`` drops them
    silently.

    Sources and monitors are deliberately **not** included: they do not affect ε, and validation
    often changes only a monitor (checking ε for CavityFOM, for instance, means taking out the
    monitor that carries apodization).
    """
    h = hashlib.sha256()
    h.update(library(sim).__version__.encode())
    h.update(repr(coord_key).encode())
    h.update(repr(freq).encode())
    h.update(str(bool(sim.subpixel)).encode())
    # The global knob changes the result of sim.epsilon too: with it on, even a sim with
    # subpixel=False goes through the extras C++ engine (PEC marks 432 cells instead of the 368 of
    # point sampling). Leaving it out of the key lets the two contaminate each other.
    # None must not be folded into False: tidy3d reads None as "use extras if it is there", a
    # different convention from the staircasing of an explicit False.
    h.update(repr(local_subpixel_switch(sim)).encode())
    h.update(sim.subpixel.json().encode() if hasattr(sim.subpixel, "json") else b"-")
    h.update(sim.medium.json().encode())
    hash_data_arrays(sim.medium, h)
    for s in sim.structures:
        h.update(s.json().encode())
        hash_data_arrays(s, h)          # json drops the data, so feed the arrays separately
    # What else decides the volumetric structures; hashed only when set, so that the keys of
    # simulations without it stay as they were.
    for element in getattr(sim, "lumped_elements", ()):
        h.update(element.json().encode())
    if getattr(sim, "structure_priority_mode", "equal") != "equal":
        h.update(sim.structure_priority_mode.encode())
    for ax in "xyz":
        h.update(np.ascontiguousarray(
            np.asarray(getattr(sim.grid.boundaries, ax), dtype=np.float64)).tobytes())
    return h.hexdigest()[:32]


def mix_key(sim: td.Simulation) -> str:
    """Identifies what the fractions of OpenEM's own averaging depend on
    (:func:`openem.scene.geometry.mix_of`): structures, media and grid, and the boundaries, because
    a periodic axis changes the volume on its first grid line and an absorbing layer may extrude
    the structures."""
    return _eps_cache_key(sim, "", None) + sim.boundary_spec.json()


def own_averaging(sim: td.Simulation, coord_key: str) -> bool:
    """Whether this query is answered by OpenEM's own subpixel averaging."""
    if not sim.subpixel or coord_key not in COORD_KEYS:
        return False
    return is_own(sim) or (local_subpixel_switch(sim) is False and averaging() == "native")


#: tidy3d expresses conductivity in S/µm, SI in S/m. The scalar path inverts it through
#: ``sigma_from_eps`` and comes out in SI naturally; the tensor path reads the ``conductivity``
#: field directly and has to multiply itself.
SIGMA_T3D_TO_SI = 1.0e6


def has_tensor(sim: td.Simulation) -> bool:
    """Whether the scene holds a ``FullyAnisotropicMedium`` (on a structure or as background)."""
    if name_of(sim.medium) == "FullyAnisotropicMedium":
        return True
    return any(name_of(st.medium) == "FullyAnisotropicMedium"
               for st in media_structures(sim))


def tensor_free_sim(sim: td.Simulation) -> td.Simulation:
    """The copy used for scalar ε/σ queries: tensor media taken out of the scene, grid pinned.

    - A ``FullyAnisotropicMedium`` on a **structure** is deleted outright (the same idea as
      ``pec_free_sim``): the material of a tensor cell is expressed entirely by the entry table of
      :func:`tensor_entries` (staircased, the same convention as the reference implementation,
      since tidy3d itself does no subpixel averaging for fully anisotropic media, as its docstring
      says), and the scalar arrays on those cells are overwritten by pass-through and never reach
      the physics.
    - A tensor **background** is replaced by a lossless diagonal ``AnisotropicMedium`` (the
      diagonal of ε), so the downstream consumers of the scalar arrays (PML profile, shutoff energy
      weighting, the 1D background check of TFSF) get the diagonal approximation of the tensor
      rather than vacuum. σ is deliberately left out: all tensor σ goes down the tensor path, and
      carrying it here would instead trigger the "lossy + subpixel" fail closed.
      Note that the previous point, "the scalar arrays on those cells are overwritten by
      pass-through", does **not** hold for a tensor background: with a tensor background every cell
      in the domain is a true tensor entry (``bg=0`` in :func:`tensor_entries`), and the diagonal
      copy here only feeds the PML/shutoff/TFSF checks, never the physics.
    """
    lib = library(sim)
    kw: dict = {"grid_spec": pinned_grid(sim)}
    if name_of(sim.medium) == "FullyAnisotropicMedium":
        e = np.asarray(sim.medium.permittivity, dtype=np.float64)
        kw["medium"] = lib.AnisotropicMedium(
            xx=lib.Medium(permittivity=float(e[0, 0])),
            yy=lib.Medium(permittivity=float(e[1, 1])),
            zz=lib.Medium(permittivity=float(e[2, 2])))
    keep = [s for s in sim.structures
            if name_of(s.medium) != "FullyAnisotropicMedium"]
    if len(keep) != len(sim.structures):
        kw["structures"] = keep
    sim2 = sim.updated_copy(**kw)
    _assert_same_grid(sim, sim2, "swapping out tensor media + from_grid")
    return sim2


def _dilate3(mask: np.ndarray, periodic: tuple[bool, bool, bool]) -> np.ndarray:
    """3×3×3 box dilation. Periodic axes wrap around, non-periodic axes stop at the edge (there are
    no cells outside the domain that would need pass-through)."""
    out = mask
    for ax in range(3):
        m = out
        lo = np.roll(m, 1, axis=ax)
        hi = np.roll(m, -1, axis=ax)
        if not periodic[ax]:
            sl_lo = [slice(None)] * 3
            sl_lo[ax] = slice(0, 1)
            lo[tuple(sl_lo)] = False
            sl_hi = [slice(None)] * 3
            sl_hi[ax] = slice(-1, None)
            hi[tuple(sl_hi)] = False
        out = m | lo | hi
    return out


def _tensor_media_index(sim: td.Simulation, structs: list) -> tuple[list, int, list[int]]:
    """``(tensor_media, bg, struct_idx)``: the list of tensor media, the index of the background
    (-2 = not a tensor), and the tensor medium index of each structure (-2 = not a tensor)."""
    tensor_media: list = []
    struct_idx: list[int] = []          # tensor medium index per structure, -2 = not a tensor
    if name_of(sim.medium) == "FullyAnisotropicMedium":
        tensor_media.append(sim.medium)
        bg = 0
    else:
        bg = -2
    for st in structs:
        if name_of(st.medium) == "FullyAnisotropicMedium":
            tensor_media.append(st.medium)
            struct_idx.append(len(tensor_media) - 1)
        else:
            struct_idx.append(-2)
    return tensor_media, bg, struct_idx


def _governing_masks(sim: td.Simulation, structs: list, struct_idx: list[int],
                     bg: int, shape) -> list[np.ndarray]:
    """One ``gov (nx,ny,nz) int32`` array per component: which tensor medium governs that Yee point
    (-2 = not a tensor). Structures follow tidy3d's priority: later ones override earlier ones."""
    masks = []
    for ax_name in "xyz":
        xs, ys, zs = yee_coords(sim, ax_name, meters=False)     # tidy3d's µm coordinates
        gov = np.full(shape, bg, dtype=np.int32)
        for st, si in zip(structs, struct_idx):
            inside = st.geometry.inside_meshgrid(xs, ys, zs)
            if inside.shape != shape:
                raise AssertionError(
                    f"inside_meshgrid shape {inside.shape} != grid {shape}")
            gov[inside] = si
        masks.append(gov)
    return masks


def _true_entries(c: int, gov: np.ndarray, tensor_media: list) -> tuple:
    """The true tensor entries ``(comp, cell, eps, sigma)`` of component ``c`` (σ already in
    S/m)."""
    flat = np.flatnonzero(gov >= 0)
    gv = gov.ravel()[flat]
    n = flat.size
    et = np.empty((n, 3, 3))
    st_ = np.empty((n, 3, 3))
    for mi, med in enumerate(tensor_media):
        sel = gv == mi
        if not sel.any():
            continue
        et[sel] = np.asarray(med.permittivity, dtype=np.float64)
        st_[sel] = np.asarray(med.conductivity, dtype=np.float64) * SIGMA_T3D_TO_SI
    return np.full(n, c, dtype=np.int32), flat.astype(np.int64), et, st_


def _halo_entries(c: int, gov: np.ndarray, dilated: np.ndarray,
                  eps_c: np.ndarray, sigma_c: np.ndarray | None) -> tuple:
    """The diagonal halo entries ``(comp, cell, eps, sigma)`` of component ``c``: the diagonal
    element takes the ε/σ the scalar path has in that cell, the other diagonal entries are 1."""
    halo = np.flatnonzero(dilated & (gov < 0))
    nh = halo.size
    eh = np.tile(np.eye(3), (nh, 1, 1))
    eh[:, c, c] = eps_c.ravel()[halo]
    sh = np.zeros((nh, 3, 3))
    if sigma_c is not None:
        sh[:, c, c] = sigma_c.ravel()[halo]
    return np.full(nh, c, dtype=np.int32), halo.astype(np.int64), eh, sh


def _note_growth(tensor_media: list) -> None:
    """Say it where a medium has both an off-diagonal permittivity and a gyrotropic conductivity on
    the same two axes. Off the diagonal the fields are averaged over four neighbours, so the two do
    not cancel exactly in the energy balance, and in long runs the fields can grow slowly; with
    either of the two alone they do not."""
    for med in tensor_media:
        eps, sigma = (np.asarray(getattr(med, name), dtype=np.float64)
                      for name in ("permittivity", "conductivity"))
        if np.any((eps - np.diag(np.diag(eps)) != 0) & (sigma != sigma.T)):
            note("a FullyAnisotropicMedium has a permittivity off the diagonal and an antisymmetric "
                 "conductivity on the same two axes: in long runs its fields can grow slowly, so "
                 "watch that they die away (field_decay in the log)")


def tensor_entries(sim: td.Simulation, grid, eps: dict[str, np.ndarray],
                   sigma: dict[str, np.ndarray | None], pec: dict | None = None, disp=None,
                   disp_mix=None) -> tuple:
    """Entry table for ``FullyAnisotropicMedium`` (:class:`model.TensorEps`), with the tables of
    the dispersive cells as they are beside it: ``(tensor, disp, disp_mix)``.

    **Staircasing**: if the Yee sample point of component ``c`` falls inside a tensor medium, that
    (comp, cell) gets one true tensor entry. This follows the same convention as the reference
    implementation, since tidy3d states explicitly that fully anisotropic media get no subpixel
    averaging (docstring in medium.py), so nothing extra is conceded here. Structures follow
    tidy3d's priority: later ones override earlier ones.

    The 4-neighbor average of a true tensor entry requires its neighbors to go through
    pass-through as well, so a ring of **diagonal halo** entries is laid around the tensor mask:
    the diagonal element takes the ε/σ the scalar path has in that cell and the other diagonal
    entries are 1, which makes the update equation of these entries degenerate verbatim into the
    scalar path (top of ``kernels/tensor.cu``).

    Conducting cells (``pec``) get no entry: their E is zero, and that is what the average of a
    neighbor reads there. A dispersive cell in the ring keeps its poles, and its entry their
    implicit coupling; a cell on a slanted dispersive interface passes its curl through already.
    Dispersive cells that a tensor medium covers lose their poles.
    """
    from openem.model import TensorEps
    from openem.scene.dispersion import without

    structs = media_structures(sim)
    tensor_media, bg, struct_idx = _tensor_media_index(sim, structs)

    shape = grid.shape
    masks = _governing_masks(sim, structs, struct_idx, bg, shape)

    periodic = tuple(a.is_periodic for a in grid.axes)
    union = (masks[0] >= 0) | (masks[1] >= 0) | (masks[2] >= 0)
    dilated = _dilate3(union, periodic)

    if pec is not None:
        for gov, key in zip(masks, E_KEYS):
            gov.ravel()[pec[key]] = -2
    if disp is not None:
        disp, disp_mix = without(disp, disp_mix, [np.flatnonzero(gov >= 0) for gov in masks], shape)

    comp_l, cell_l, eps_l, sig_l = [], [], [], []
    for c in range(3):
        key = E_KEYS[c]
        gov = masks[c]
        ring = dilated
        if pec is not None or disp_mix is not None:
            ring = dilated.copy()
            if pec is not None:
                ring.ravel()[pec[key]] = False
            if disp_mix is not None:
                ring.ravel()[disp_mix.cell[disp_mix.comp == c]] = False
        for entry in (_true_entries(c, gov, tensor_media),
                      _halo_entries(c, gov, ring, eps[key], sigma[key])):
            comp_l.append(entry[0])
            cell_l.append(entry[1])
            eps_l.append(entry[2])
            sig_l.append(entry[3])

    _note_growth(tensor_media)
    comp, cell = np.concatenate(comp_l), np.concatenate(cell_l)
    held = None
    if disp is not None and disp.n_entry:
        held = np.empty(comp.size)
        for c, dense in enumerate(disp.g_dense(shape)):
            held[comp == c] = dense.ravel()[cell[comp == c]]
    return TensorEps(comp=comp, cell=cell, eps=np.concatenate(eps_l), sigma=np.concatenate(sig_l),
                     g=held), disp, disp_mix


#: Tolerance for deciding "pure conductivity". The σ of a pure conductor is **strictly**
#: independent of frequency (measured on BeerLambert: the values inverted at the two frequencies
#: are bitwise identical), so this can be kept extremely tight; any real dispersion goes far past
#: it.
#: The lenient verdict for "lossy + subpixel". Subpixel averaging only stops Im(ε) being
#: proportional to 1/ω in **the thin layer at the interface**, and the other cells stay just as
#: clean: measured on a dielectric sphere (2 THz, σ=50 S/m) the drift had median 0 and worst
#: 2.9e-4, with 16/405224 = 0.004% of cells over tolerance. When both the fraction of
#: over-tolerance cells and the drift stay inside these two lines, take the σ inverted at the
#: reference frequency, carry on and print the cell count; past them, still fail closed.
#: For a simulation of :mod:`openem.em` there are no such lines: the alternative is the whole
#: simulation in steps, which is off by the size of a cell in the same places (a copper line of
#: 2 x 1 um with slanted parts then had 10.9 ohm instead of 13), and the σ of these few cells is
#: right at the reference frequency.
SIGMA_SUBPIXEL_SOFT_FRAC = 0.02
SIGMA_SUBPIXEL_SOFT_DRIFT = 1e-2

SIGMA_FREQ_RTOL = 1e-6   # loosened from 1e-9: the C++ read-back path of subpixel
# averaging introduces ~1e-8 of roundoff in the σ inversion (not real dispersion; real dispersion
# drifts by far more than 1e-6). It only lets things through, it changes no exported number.

#: Threshold for calling a cell PEC. Sampling ε on PEC, tidy3d always returns
#: ``constants.pec_val`` (-1e8, a real scalar): on the small-sphere scene, measured under both
#: conventions (subpixel on and off), that is the **only** negative value that shows up, it cannot
#: be confused with any physical ε, and there is no "averaged intermediate negative value". Half of
#: it is used as the threshold.
PEC_EPS_THRESHOLD = 0.5 * -1e8


def is_lossy_metal(medium) -> bool:
    """A medium that is a perfect conductor on the grid without being a ``PECMedium``
    (``LossyMetalMedium``): its loss is on its faces (:mod:`openem.scene.surface`)."""
    return name_of(medium) != "PECMedium" and is_pec_like(medium)


def has_pec(sim: td.Simulation) -> bool:
    """Whether the scene has a PEC structure (a lossy metal is one on the grid). A PEC background
    is rejected in :func:`refuse_unsupported`."""
    return any(is_pec_like(st.medium) for st in sim.structures)


#: A field component belongs to a conductor that is there or begins there. Whether it does is
#: asked this part of the smallest cell to either side of it along every axis, see
#: :func:`conducting`.
SURFACE_MARGIN = 1e-6

#: In the copy that tells the conductors apart (:func:`pec_point_sample_sim` with ``marked``) the
#: conductor at place ``i`` of the structures is a plain medium of the permittivity
#: ``CONDUCTOR_MARK + i``: above the permittivity of every material, and exact as a number.
CONDUCTOR_MARK = 1e9


def surface_margins(sim: td.Simulation) -> tuple[float, float, float]:
    """Per axis, how far from a field component the conductors are looked for
    (:data:`SURFACE_MARGIN`)."""
    sizes = sim.grid.sizes
    return tuple(SURFACE_MARGIN * float(np.min(np.asarray(getattr(sizes, a)))) for a in "xyz")


def with_thickness(geometry, margins):
    """``geometry`` with a thickness of four ``margins`` along an axis where it has none: a box
    without a size, a cylinder or a polygon slab without a length, and the same in the parts of a
    group, in the two shapes of an operation and in a shape that is turned, moved or scaled. The
    points that :func:`conducting` asks lie beside the plane of a sheet, and with this they lie in
    the sheet. Any other geometry is returned as it is."""
    kind = name_of(geometry)
    if kind == "Box" and not all(geometry.size):
        return geometry.updated_copy(
            size=tuple(s if s else 4 * m for s, m in zip(geometry.size, margins)))
    if kind == "Cylinder" and not geometry.length:
        return geometry.updated_copy(length=4 * margins[geometry.axis])
    if kind == "PolySlab" and geometry.slab_bounds[1] <= geometry.slab_bounds[0]:
        lo, hi = geometry.slab_bounds
        m = margins[geometry.axis]
        return geometry.updated_copy(slab_bounds=(lo - 2 * m, hi + 2 * m))
    if kind == "GeometryGroup":
        parts = tuple(with_thickness(g, margins) for g in geometry.geometries)
        if any(new is not old for new, old in zip(parts, geometry.geometries)):
            return geometry.updated_copy(geometries=parts)
    if kind == "ClipOperation":
        first, second = (with_thickness(g, margins) for g in (geometry.geometry_a, geometry.geometry_b))
        if first is not geometry.geometry_a or second is not geometry.geometry_b:
            return geometry.updated_copy(geometry_a=first, geometry_b=second)
    if kind == "Transformed":
        least = np.linalg.svd(np.asarray(geometry.transform)[:3, :3], compute_uv=False).min()
        base = with_thickness(geometry.geometry, (max(margins) / least,) * 3)
        if base is not geometry.geometry:
            return geometry.updated_copy(geometry=base)
    return geometry


def _flat_along(geometry) -> bool:
    lo, hi = geometry.bounds
    return any(b == a for a, b in zip(lo, hi))


def with_round_surface_out(geometry, margins):
    """``geometry`` with its round surface two ``margins`` further out: the radius of a cylinder
    or a sphere, and the same in the parts of a group. Any other geometry is returned as it is.

    This is for the structures that are no conductors. A round surface holds the points that
    lie on it, whatever it bounds: on a round conductor they are conducting, and on the wall of a
    round opening in a conductor they are free, as Tidy3D has them where the numbers are exact.
    The staircase of a round shape is then the same in both, the one that has the right area on
    the average. The eight points that :func:`conducting` asks beside such a point all lie in
    the opening once its radius is two margins larger, so the point is free whichever way the
    last bit falls. A later round shape that only touches a conductor from outside takes the
    line or the point of contact in the same way, where that lies on the grid."""
    kind = name_of(geometry)
    if kind == "Cylinder":
        across = max(m for axis, m in enumerate(margins) if axis != geometry.axis)
        return geometry.updated_copy(radius=geometry.radius + 2 * across)
    if kind == "Sphere":
        return geometry.updated_copy(radius=geometry.radius + 2 * max(margins))
    if kind == "GeometryGroup":
        parts = tuple(with_round_surface_out(g, margins) for g in geometry.geometries)
        if any(new is not old for new, old in zip(parts, geometry.geometries)):
            return geometry.updated_copy(geometries=parts)
    return geometry


def moved(geometry, axis: int, position: float):
    """A flat box, cylinder or polygon slab, or a group of them, in the plane at ``position`` along
    ``axis``; None for any other shape."""
    kind = name_of(geometry)
    if kind in ("Box", "Cylinder"):
        center = list(geometry.center)
        center[axis] = position
        return geometry.updated_copy(center=tuple(center))
    if kind == "PolySlab":
        return geometry.updated_copy(slab_bounds=(position, position))
    if kind == "GeometryGroup":
        parts = tuple(moved(g, axis, position) for g in geometry.geometries)
        return None if None in parts else geometry.updated_copy(geometries=parts)
    return None


def conducting_sheets(sim: td.Simulation) -> td.Simulation:
    """``sim`` with every sheet of the medium ``PEC2D`` as a sheet of a ``PECMedium``, on the grid
    line nearest to it, which is where both libraries put a two-dimensional medium. The grid
    stays. A lumped element that is connected through such sheets becomes structures as well, whose names
    say so (:data:`openem.scene.geometry.ELEMENT`). A simulation without such a sheet is returned as it is."""
    from openem.scene.geometry import ELEMENT

    def perfect(medium) -> bool:
        return name_of(medium) == "Medium2D" and name_of(medium.ss) == "PECMedium"

    wired = [e for e in sim.lumped_elements if getattr(e, "dist_type", "on") != "on"]
    structures = [*sim.structures, *(st.updated_copy(name=f"{ELEMENT}{e.name}_{i}") for e in wired
                                     for i, st in enumerate(e.to_structures(sim.grid)))]
    if not any(perfect(st.medium) for st in structures):
        return sim
    lib, sts = library(sim), []
    for st in structures:
        if perfect(st.medium):
            low, high = st.geometry.bounds
            axis = int(np.argmin(np.subtract(high, low)))
            lines = np.asarray(getattr(sim.grid.boundaries, "xyz"[axis]), dtype=np.float64)
            line = float(lines[np.argmin(np.abs(lines - low[axis]))])
            shape = moved(st.geometry, axis, line)
            if shape is None:
                raise NotImplementedError(
                    f"a perfectly conducting sheet (PEC2D) of the shape {name_of(st.geometry)} is "
                    "not supported: use Box, Cylinder, PolySlab or a GeometryGroup of them")
            st = st.updated_copy(geometry=shape, medium=lib.PECMedium())
        sts.append(st)
    out = sim.updated_copy(structures=sts, grid_spec=pinned_grid(sim),
                           lumped_elements=[e for e in sim.lumped_elements if e not in wired])
    _assert_same_grid(sim, out, "PEC2D to PECMedium + from_grid")
    return out


def pec_point_sample_sim(sim: td.Simulation, marked: bool = False) -> td.Simulation:
    """The copy used for PEC mask queries: ``subpixel=False``, plain Yee point sampling.

    For PEC we only do **staircasing**: if the Yee sample point of that component falls inside PEC,
    E in that cell is identically 0 (ca=cb=0 in the solver). The mask has to be taken under the
    **point-sampling** convention. Measured on a sphere of radius 0.22 µm, the three conventions
    mark different numbers of cells (``PECConformal`` 304, ``Staircasing`` under the subpixel
    engine 432, point sampling 368), and only point sampling agrees cell by cell with "the Yee
    point is inside the geometry" (locked down by tests/test_pec.py). Staircasing instead of the
    conformal treatment the reference implementation uses by default is a **known accuracy
    concession**.

    This copy only produces the mask: ε is still queried on the original sim (the subpixel
    averaging between media must not be lost), and dt also comes from the original sim (the
    ``timestep_reduction`` of PECConformal has to be kept to stay step-for-step aligned with the
    reference implementation). subpixel does not affect the grid, which is asserted here as well
    (fail closed).

    The copy is asked through :func:`conducting`, which is why the structures without a thickness
    get one here (:func:`with_thickness`) and the round ones that are no conductors a little
    more radius (:func:`with_round_surface_out`). With ``marked`` the conductors are no perfect
    conductors but each a medium of its own (:data:`CONDUCTOR_MARK`), for
    :func:`conductors_at` to tell them apart.
    """
    # LossyMetal → PECMedium: only point sampling returns pec_val, which is what enters the mask.
    # Changing a structure makes AutoGrid move the grid, so pin it to the original grid.
    margins = surface_margins(sim)
    lib = library(sim)

    def for_sampling(place, st):
        if is_a(st.medium, "Medium2D"):       # tidy3d gives these a thickness itself
            return st
        geometry, medium = with_thickness(st.geometry, margins), st.medium
        if not is_pec_like(medium):
            geometry = with_round_surface_out(geometry, margins)
        elif _flat_along(geometry):
            raise NotImplementedError(
                f"structure {place}{f' ({st.name})' if st.name else ''}: a conductor without a "
                f"thickness in the form of a {name_of(st.geometry)}. Give it a small thickness")
        elif marked:
            medium = lib.Medium(permittivity=CONDUCTOR_MARK + place)
        elif is_lossy_metal(medium):
            medium = lib.PECMedium()
        if geometry is st.geometry and medium is st.medium:
            return st
        return st.updated_copy(geometry=geometry, medium=medium)

    sts = [for_sampling(place, st) for place, st in enumerate(sim.structures)]
    sim2 = sim.updated_copy(subpixel=False, structures=sts,
                            grid_spec=pinned_grid(sim))
    _assert_same_grid(sim, sim2, "turning subpixel off + LossyMetal→PEC + sheets + from_grid")
    return sim2


def _conductor_cells(sim: td.Simulation) -> list | None:
    """Per axis, the first cell and one past the last cell that a conductor of ``sim`` can reach;
    None without any."""
    lines = [np.asarray(getattr(sim.grid.boundaries, a), dtype=float) for a in "xyz"]
    margins = surface_margins(sim)
    lo, hi = [len(v) for v in lines], [0, 0, 0]
    for st in sim.structures:
        if not is_pec_like(st.medium):
            continue
        low, high = st.geometry.bounds
        for a in range(3):
            first = int(np.searchsorted(lines[a], low[a] - margins[a], side="left")) - 1
            last = int(np.searchsorted(lines[a], high[a] + margins[a], side="right")) + 1
            lo[a] = min(lo[a], max(first, 0))
            hi[a] = max(hi[a], min(last, len(lines[a]) - 1))
    if any(b <= a for a, b in zip(lo, hi)):
        return None
    return list(zip(lo, hi))


def _without_crowds(copy: td.Simulation) -> tuple:
    """A sampling copy without its conductors that are groups of very many spheres
    (:mod:`openem.scene.balls`), and for each of those the test of a point, the permittivity it
    has in the copy, and the tests of the structures that win over it."""
    order = list(copy.scene.sorted_structures)
    values = {}
    for i, st in enumerate(order):
        if is_a(st.medium, "Medium2D"):         # tidy3d gives these their thickness as it goes
            return copy, []
        if not balls.many(st.geometry):
            continue
        if is_pec_like(st.medium):
            values[i] = 2 * PEC_EPS_THRESHOLD
        elif getattr(st.medium, "permittivity", 0) >= CONDUCTOR_MARK:       # a marked conductor
            values[i] = st.medium.permittivity
    if not values:
        return copy, []
    crowds = [(balls.inside(order[i].geometry), value,
               [balls.inside(st.geometry) if balls.many(st.geometry) else st.geometry.inside
                for st in order[i + 1:]]) for i, value in values.items()]
    rest = [st for i, st in enumerate(order) if i not in values]
    return copy.updated_copy(structures=rest), crowds


def _beside(copy: td.Simulation, coord_key: str, freq: float | None, cells: list):
    """The real part of the permittivity of a sampling copy at the eight points that lie
    :data:`SURFACE_MARGIN` of the smallest cell to either side of every field component of
    ``coord_key`` in the ``cells``, along every axis: eight arrays of those cells, one after
    another.

    The query must **turn off** the extras global knob: with it on, even a sim with
    subpixel=False goes through the C++ engine and what gets marked is not the point-sampling
    convention (432 vs 368, see :func:`pec_point_sample_sim`).

    Conductors that are groups of very many spheres (:mod:`openem.scene.balls`) are asked here
    and laid over the answer for the rest, where no later structure holds the point.
    """
    lines = [np.asarray(getattr(copy.grid.boundaries, a), dtype=float) for a in "xyz"]
    margins = surface_margins(copy)
    part = [v[lo:hi + 1] for v, (lo, hi) in zip(lines, cells)]
    shape = tuple(hi - lo for lo, hi in cells)
    lib = library(copy)
    copy, crowds = _without_crowds(copy)
    for signs in itertools.product((-1.0, 1.0), repeat=3):
        moved = lib.Grid(boundaries=lib.Coords(
            **{a: v + sign * m for a, v, sign, m in zip("xyz", part, signs, margins)}))
        with local_subpixel(False):
            eps = copy.epsilon_on_grid(grid=moved, coord_key=coord_key, freq=freq)
        eps = np.real(np.asarray(eps)).reshape(shape)
        if crowds:
            at = moved[coord_key]
            points = np.meshgrid(*(np.asarray(getattr(at, a), dtype=float) for a in "xyz"),
                                 indexing="ij")
            eps = eps.copy()
            for holds, value, later in crowds:
                here = holds(*points)
                for shape_later in later:
                    here &= ~np.asarray(shape_later(*points), dtype=bool)
                eps[here] = value
        yield eps


def conducting(sim_mask: td.Simulation, coord_key: str, freq: float | None = None) -> np.ndarray:
    """Whether the field components of ``coord_key`` are conducting: a boolean array of the grid,
    for a copy that :func:`pec_point_sample_sim` has made.

    A field component belongs to a conductor that is there or begins there. Asked at the place of
    the component, that is a matter of the last bit wherever a surface lies on a grid line, and
    grid lines are where the mesh generator puts the surfaces of conductors: Tidy3D takes a point
    as inside a box when its distance from the centre is at most half the size, and of the points
    on the faces of boxes with arbitrary bounds it leaves a quarter out. So the eight points
    beside the component are asked (:func:`_beside`). None of them is on a surface, and the
    component is conducting when one of them is in a conductor by Tidy3D's own rule, the later
    structure winning. Then

    - a face, an edge or a corner of a conductor on a grid line belongs to the conductor, also
      where a dielectric that is listed later touches it;
    - an opening that a later structure cuts into a conductor is as wide and as deep as it is
      drawn: its flat walls are conducting, and its mouth is open also where the end of the
      opening and the face of the conductor are one plane;
    - a sheet keeps its components where a later structure lies against one side of it, and
      loses them where a later structure holds it in its inside or is a sheet in its plane;
    - a point on a round surface belongs to the round shape: conducting on a round conductor,
      free on the wall of a round opening (:func:`with_round_surface_out`).
    """
    out = np.zeros(tuple(int(n) for n in sim_mask.grid.num_cells), dtype=bool)
    cells = _conductor_cells(sim_mask)
    if cells is None:
        return out
    window = out[tuple(slice(lo, hi) for lo, hi in cells)]       # a view: written in place
    for eps in _beside(sim_mask, coord_key, freq, cells):
        window |= eps <= PEC_EPS_THRESHOLD
    return out


def conducting_edges(sim_mask: td.Simulation, freq: float | None = None) -> list[np.ndarray]:
    """:func:`conducting` for the three components of E, with the walls in steps closed.

    An edge of the grid is conducting by what lies at its middle. On a wall that is not along the
    grid some edges then end outside the conductor, like hairs. The charge on them counts, but no
    current can run from one to the next: the capacitance is that of a larger conductor than the
    inductance, and a wave along the wall is too slow (by 9 % in a round coaxial line with 21
    cells across it). So a face of the grid with three conducting edges gets its fourth, when an
    end of that one lies outside the conductors. Where both ends lie on or in a conductor the edge
    stays as it is: the closed end of a slit with a width of one cell looks the same but for that.
    """
    masks = [conducting(sim_mask, key, freq) for key in COORD_KEYS]
    cells = _conductor_cells(sim_mask)
    if cells is None:
        return masks
    ends = boundary_types(sim_mask)
    walls = [[kind == "PECBoundary" for kind in pair] for pair in ends]
    seen = [m.copy() for m in masks]                 # with the conducting walls of the domain
    for a in range(3):
        for b in ((a + 1) % 3, (a + 2) % 3):
            if walls[b][0]:
                seen[a][_layer(b, 0)] = True

    def further(a, b):
        """The edges along ``a`` one cell further along ``b``. Those on the far side of the domain
        have no place in the arrays: a conducting wall, or what the layer before them is."""
        out = _shifted(seen[a], b, wrap=ends[b][0] in PERIODIC)
        if ends[b][0] not in PERIODIC:
            out[_layer(b, -1)] = True if walls[b][1] else seen[a][_layer(b, -1)]
        return out

    found = [np.zeros_like(m) for m in masks]
    for n in range(3):                              # the faces across n
        for a, b in (((n + 1) % 3, (n + 2) % 3), ((n + 2) % 3, (n + 1) % 3)):
            # the two edges along a of every face, and its edges along b
            here, there = seen[a], further(a, b)
            sides = seen[b] & further(b, a)
            found[a] |= sides & there & ~here
            found[a] |= _shifted(sides & here & ~there, b, -1, wrap=ends[b][0] in PERIODIC)
    lines = [np.asarray(getattr(sim_mask.grid.boundaries, a), dtype=float) for a in "xyz"]
    for a, new in enumerate(found):
        index = np.array(np.nonzero(new))
        inside = np.ones(index.shape[1], dtype=bool)
        for end in (0, 1):
            at = index.copy()
            at[a] += end
            held = in_conductor(sim_mask, [lines[d][at[d]] for d in range(3)])
            for d in range(3):
                for wall, place in zip(walls[d], (0, lines[d].size - 1)):
                    held |= wall & (at[d] == place)
            inside &= held
        masks[a][tuple(index[:, ~inside])] = True
    return masks


def _layer(axis: int, place: int) -> tuple:
    """The index of one layer across ``axis`` in an array of the grid."""
    return tuple(place if d == axis else slice(None) for d in range(3))


def _shifted(values: np.ndarray, axis: int, by: int = 1, fill=0, wrap=False) -> np.ndarray:
    """``values`` read one cell further along ``axis``, or one cell back with ``by`` -1; past the end
    ``fill``, or with ``wrap`` what is at the other end."""
    if wrap:
        return np.roll(values, -by, axis)
    out = np.full_like(values, fill)
    to, of = [slice(None)] * values.ndim, [slice(None)] * values.ndim
    to[axis], of[axis] = (slice(0, -1), slice(1, None))[::by]
    out[tuple(to)] = values[tuple(of)]
    return out


def in_conductor(sim_mask: td.Simulation, points: list) -> np.ndarray:
    """Whether points of the grid lie in a conductor or on one, asked beside them as
    :func:`conducting` does for the field components."""
    out = np.zeros(points[0].size, dtype=bool)
    if not out.size:
        return out
    asked = [(balls.inside(st.geometry) if balls.many(st.geometry) else st.geometry.inside,
              is_pec_like(st.medium)) for st in reversed(sim_mask.scene.sorted_structures)]
    for signs in itertools.product((-1.0, 1.0), repeat=3):
        moved = [p + sign * m for p, sign, m in zip(points, signs, surface_margins(sim_mask))]
        left = ~out
        for inside, conducts in asked:
            here = left & np.asarray(inside(*moved), dtype=bool)
            left &= ~here
            if conducts:
                out |= here
    return out


def conductors_at(sim: td.Simulation, pec: dict, freq: float | None = None, near: list | None = None) -> dict:
    """For the conducting field components ``pec`` (flat indices per key of ``E_KEYS``), the
    place in ``sim.structures`` of the conductor each belongs to, and -1 where none of the
    conducting structures has it. Asked as in :func:`conducting`; where conductors meet, the
    component belongs to the one that is listed last, as a point that two structures cover does.
    An edge that only closes a face (:func:`conducting_edges`) belongs to the conductor of the
    edges beside it. ``near``: per axis the first cell and one past the last that hold all of ``pec`` and
    the cells next to them; the whole grid is asked by default.
    """
    cells = _conductor_cells(sim)
    if cells is not None and near is not None:
        cells = [(max(lo, a), max(min(hi, b), max(lo, a))) for (lo, hi), (a, b) in zip(cells, near)]
    if cells is None:
        return {key: np.full(pec[key].size, -1, dtype=np.int64) for key in E_KEYS}
    copy = pec_point_sample_sim(sim, marked=True)
    shape = tuple(int(n) for n in sim.grid.num_cells)
    places = []
    for coord_key in COORD_KEYS:
        place = np.full(tuple(hi - lo for lo, hi in cells), -1, dtype=np.int64)
        for eps in _beside(copy, coord_key, freq, cells):
            marks = np.where(eps >= CONDUCTOR_MARK - 0.5, np.rint(eps - CONDUCTOR_MARK), -1.0)
            np.maximum(place, marks.astype(np.int64), out=place)
        places.append(place)
    out = {}
    for a, key in enumerate(E_KEYS):
        beside = np.full_like(places[a], -1)
        for b in ((a + 1) % 3, (a + 2) % 3):        # the other edges of the four faces at an edge
            side = np.maximum(places[b], _shifted(places[b], a, fill=-1))
            for other in (_shifted(places[a], b, 1, -1), side, _shifted(places[a], b, -1, -1),
                          _shifted(side, b, -1, -1)):
                np.maximum(beside, other, out=beside)
        place = np.where(places[a] < 0, beside, places[a])
        index = np.unravel_index(pec[key], shape)
        out[key] = place[tuple(i - lo for i, (lo, _) in zip(index, cells))]
    return out


def pec_free_sim(sim: td.Simulation) -> td.Simulation:
    """The copy used for ε queries: PEC structures removed, grid pinned to the original grid.

    PEC has no usable ε: on cells touching a PEC face, the subpixel engine returns a mixed value
    contaminated with pec_val (measured on a 624³ sphere, 31,000 cells per component with
    ε∈(1,2), which amounts to wrapping the sphere in a fake dielectric shell). The staircasing
    semantics are "E≡0 on masked cells, every other cell takes its ε from the material layout
    **without any PEC**", so the query goes straight to a copy with the PEC structures deleted: the
    subpixel averaging between media is kept exactly as it was and PEC contamination is zero. The
    grid is pinned with ``GridSpec.from_grid``, since deleting a structure moves the grid in an
    AutoGrid scene.

    Structure priority is not lost: the mask comes from point sampling on the **complete** sim, so
    a dielectric structure that comes after the PEC and covers it keeps those points out of the
    mask, while deleting the PEC here only exposes the medium underneath it.
    """
    keep = [s for s in sim.structures if not is_pec_like(s.medium)]
    sim2 = sim.updated_copy(structures=keep,
                            grid_spec=pinned_grid(sim))
    _assert_same_grid(sim, sim2, "deleting PEC structures + from_grid")
    return sim2


def without_frames(sim: td.Simulation) -> td.Simulation:
    """``sim`` without the metal that Tidy3D adds on its own: the frame around a source that asks for one,
    the frame around an ``InternalAbsorber`` and the plate behind it. Its permittivity has them, though
    they are no structures of the simulation, and nothing that describes the structures tells of them.
    They are no material here: :mod:`openem.scene.oneway` holds the field at zero there. The grid stays."""
    framed = [getattr(src, "frame", None) is not None for src in sim.sources]
    if is_own(sim) or not (any(framed) or getattr(sim, "internal_absorbers", None)):
        return sim
    sources = [src.updated_copy(frame=None) if has else src for src, has in zip(sim.sources, framed)]
    out = sim.updated_copy(sources=sources, internal_absorbers=(), grid_spec=pinned_grid(sim))
    _assert_same_grid(sim, out, "leaving out frames + from_grid")
    return out


def as_solved(sim: td.Simulation) -> td.Simulation:
    """The simulation whose permittivity the solver runs with: without its conductors, if it has any.
    Whoever asks for the permittivity a second time, to make D from E for instance, asks this one: next
    to a conductor the map of ``sim`` itself is another, since no cell that touches one is averaged."""
    return pec_free_sim(sim) if has_pec(sim) else sim


def _assert_same_grid(a: td.Simulation, b: td.Simulation, what: str) -> None:
    for axn in "xyz":
        if not np.array_equal(np.asarray(getattr(a.grid.boundaries, axn)),
                              np.asarray(getattr(b.grid.boundaries, axn))):
            raise AssertionError(f"{what} must not move the grid, but the grid changed")


def grid_indices(sim: td.Simulation, grid, coord_key: str) -> list | None:
    """Per axis, the indices in the simulation grid of the Yee positions of ``coord_key`` on
    ``grid``, a part of that grid (``sim.discretize(box)``, the grid of a mode solver). None when
    a position of it is not a position of the simulation grid."""
    whole, part = sim.grid[coord_key], grid[coord_key]
    out = []
    for a in "xyz":
        w = np.asarray(getattr(whole, a), dtype=np.float64)
        q = np.atleast_1d(np.asarray(getattr(part, a), dtype=np.float64))
        if w.size == 0:
            return None
        hi = np.clip(np.searchsorted(w, q), 0, w.size - 1)
        lo = np.maximum(hi - 1, 0)
        i = np.where(np.abs(w[lo] - q) <= np.abs(w[hi] - q), lo, hi)
        tol = 1e-6 * (float(np.min(np.diff(w))) if w.size > 1 else max(1.0, abs(float(w[0]))))
        if np.any(np.abs(w[i] - q) > tol):
            return None
        out.append(i)
    return out


def epsilon_in_box(sim: td.Simulation, box, coord_key: str, freq: float | None = None):
    """Complex ε_r of one component at its Yee positions inside ``box``, with the positions:
    ``(values, [x, y, z])``. The numbers are the ones the solver is fed for ``sim``: OpenEM's own
    averaging where that is in use, tidy3d's ``sim.epsilon(box, ...)`` otherwise.

    Nothing is written to the disk cache: this serves simulations that are looked at once, such
    as the perturbed copies of a shape gradient.
    """
    sim = without_frames(mirror.complete(sim))
    if own_averaging(sim, coord_key):
        from openem.scene import geometry as _geometry
        sub = sim.discretize(box)
        index = grid_indices(sim, sub, coord_key)
        try:
            full = None if index is None else _geometry.epsilon(
                sim, coord_key, freq, mix_key(sim))
        except NotImplementedError:
            full = None       # a medium the averaging refuses: point sampling, as the run itself
        if full is not None:
            coords = [np.atleast_1d(np.asarray(getattr(sub[coord_key], a), dtype=np.float64))
                      for a in "xyz"]
            return full[np.ix_(*index)], coords
    arr = sim.epsilon(box, coord_key=coord_key, freq=freq)
    if is_own(sim):
        at = sim.discretize(box)[coord_key]
        return (np.asarray(arr, dtype=np.complex128),
                [np.atleast_1d(np.asarray(getattr(at, a), float)) for a in "xyz"])
    return (np.asarray(arr.values, dtype=np.complex128),
            [np.asarray(arr.coords[a].values, float) for a in "xyz"])


def epsilon_complex(
    sim: td.Simulation, coord_key: str, freq: float | None = None
) -> np.ndarray:
    """Complex ε_r at the Yee component positions. ``coord_key='Ex'`` samples the xx component of
    the tensor at the Ex position.

    With ``subpixel=False`` this is point sampling (the three components are identical); with
    ``subpixel=True`` it is the diagonal of the averaged tensor (the three components differ on
    interface cells), from the add-on package or from OpenEM's own averaging
    (:func:`openem.scene.subpixel.averaging`). The off-diagonal elements are identically 0 for
    axis-aligned geometry, so only the diagonal is taken.

    What Tidy3D or the add-on returns is hashed over "the inputs that affect ε" and cached in
    :data:`EPS_CACHE_DIR` (see the note there). OpenEM's own averaging keeps its fractions in
    memory instead, from which the permittivity at any frequency follows sooner than a file is
    read.

    Args:
        freq: required for lossy or dispersive materials. Passing None means infinite frequency,
            where σ contributes 0 (``Im ε = σ/(ω ε₀) → 0``), which loses the loss entirely.
    """
    sim = without_frames(mirror.complete(sim))
    if own_averaging(sim, coord_key):
        from openem.scene import geometry as _geometry
        return _geometry.epsilon(sim, coord_key, freq, mix_key(sim))
    key = _eps_cache_key(sim, coord_key, freq)
    path = EPS_CACHE_DIR / f"{key}.npz" if EPS_CACHE_DIR is not None else None
    if path is not None and path.exists():
        with np.load(path) as z:
            eps = z["eps"]
        # Entries of old versions may hold the metal of a frame, which the key does not tell of: a
        # simulation without a conductor does not take those, and its answer replaces them.
        if has_pec(sim) or not np.any(eps.real <= PEC_EPS_THRESHOLD):
            return eps

    lib = library(sim)
    box = lib.Box(center=(0, 0, 0), size=(lib.inf, lib.inf, lib.inf))
    out = np.asarray(sim.epsilon(box, coord_key=coord_key, freq=freq), dtype=np.complex128)

    if EPS_CACHE_DIR is not None:
        # Store compressed: ε has large runs of the same value, measured at about 1/40 the size.
        # Write a temp file first, then rename atomically (cache.atomic_write).
        # (Pass a file handle, not a path: np.savez appends a suffix to a path not ending in .npz.)
        EPS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        def _write(tmp):
            with open(tmp, "wb") as f:
                np.savez_compressed(f, eps=out)
        atomic_write(path, _write)
    return out




def eps_and_sigma(
    sim: td.Simulation, coord_key: str, freq: float, freq2: float
) -> tuple[np.ndarray, np.ndarray | None]:
    """``(real part of ε_r, σ)``; σ is None when there is no loss.

    σ is inverted once at each of two frequencies and the two are required to agree: the σ of a
    pure conductor does not depend on frequency, that of a dispersive material does. This test is
    more reliable than a whitelist by medium type, but it **only holds when no subpixel averaging
    was done**: the averaged complex ε no longer satisfies ``Im ∝ 1/ω``. The lenient verdict for
    "lossy + subpixel" is in the block below (:data:`SIGMA_SUBPIXEL_SOFT_FRAC` /
    :data:`SIGMA_SUBPIXEL_SOFT_DRIFT`); past it, fail closed.

    Raises:
        NotImplementedError: the σ inverted at the two frequencies disagree, which means the
            material is dispersive.
    """
    eps = epsilon_complex(sim, coord_key, freq)
    sigma = sigma_from_eps(eps, freq)
    scale = float(np.max(np.abs(sigma)))
    if scale == 0.0:
        return np.real(eps), None

    sigma2 = sigma_from_eps(epsilon_complex(sim, coord_key, freq2), freq2)
    drift = float(np.max(np.abs(sigma - sigma2))) / scale
    if drift > SIGMA_FREQ_RTOL:
        # Triage on the evidence. **Median drift 0 with only a thin layer of cells over tolerance**
        # is the signature of subpixel averaging: the σ of those cells is an intermediate value
        # between pure material values, and since the averaged complex ε no longer satisfies
        # Im ∝ 1/ω (see the lenient verdict above), inverting σ there was never defined.
        # Real dispersion makes **every cell** of that material drift.
        # The triage matters: the fallback in nb.backend that rebuilds with subpixel=False on any
        # subpixel-related error matches on whether the message contains "subpixel", so blaming
        # dispersion would make it miss the case for nothing. (Measured on FullyAnisotropic:
        # median 0, 0.02–0.09% of cells over tolerance, and |σ| on those cells spread continuously
        # over 139..9140.)
        frac_bad = float(np.mean(np.abs(sigma - sigma2) / scale > SIGMA_FREQ_RTOL))
        if bool(sim.subpixel) and frac_bad < 0.5:
            if is_own(sim):
                print(f"[openem] {coord_key}: in {frac_bad * 100:.3f}% of the cells, which a surface of a "
                      f"lossy material cuts, the mean conductivity varies with frequency (by {drift:.2g} of "
                      "the largest one at most); they take that of the reference frequency.")
                return np.real(eps), sigma
            if (frac_bad <= SIGMA_SUBPIXEL_SOFT_FRAC
                    and drift <= SIGMA_SUBPIXEL_SOFT_DRIFT):
                print(f"[openem] {coord_key}: σ drifts with frequency on "
                      f"{frac_bad * 100:.3f}% of the cells (worst {drift:.3e}), the familiar "
                      "lossy material + subpixel problem on interface cells; both the fraction "
                      f"and the magnitude are inside the lenient lines "
                      f"({SIGMA_SUBPIXEL_SOFT_FRAC:.0%} / {SIGMA_SUBPIXEL_SOFT_DRIFT:g}), so "
                      "take the σ at the reference frequency and carry on.")
                return np.real(eps), sigma
            raise NotImplementedError(
                f"{coord_key}: the inverted σ varies with frequency (relative drift "
                f"{drift:.3e} > {SIGMA_FREQ_RTOL:g}), but only {frac_bad * 100:.3f}% of the "
                "cells are over tolerance. This is **a lossy material plus subpixel averaging**: "
                "the averaged complex ε no longer satisfies Im ∝ 1/ω, so inverting σ is undefined "
                "on those boundary cells. Rebuild with subpixel=False, or wait until the "
                "convention for lossy subpixel is settled."
            )
        raise NotImplementedError(
            f"{coord_key}: the inverted σ varies with frequency ({freq / 1e12:.2f} → "
            f"{freq2 / 1e12:.2f} THz, relative drift {drift:.3e} > {SIGMA_FREQ_RTOL:g}, with "
            f"{frac_bad * 100:.1f}% of the cells over tolerance). This is a dispersive material, "
            "not a pure conductor. Dispersion has to wait for ADE."
        )
    return np.real(eps), sigma      # the two frequencies agree, σ is clean


def is_freq_independent(sim: td.Simulation) -> bool:
    """True only when every medium can be **proven** to have a frequency-independent ε; anything
    uncertain returns False.

    For a non-dispersive medium with zero conductivity, ``ε = permittivity`` does not depend on ω;
    with conductivity, ``ε(ω) = ε_r + iσ/(ωε₀)`` does. Dispersive media (Sellmeier, Lorentz,
    PoleResidue and so on) are all subclasses of ``DispersiveMedium`` and are excluded outright.

    This is only a **performance** knob (the ε monitor readout in nb.backend and the ε map
    perturbation in nb/shapegrad both use it to sample ε at a single frequency): returning False is
    merely slow, never wrong, while returning True has to genuinely hold, so any unrecognized type,
    any non-zero conductivity and any exception returns False (locked down by
    tests/test_fasteps.py). nb.backend and shapegrad used to carry one copy each (the shapegrad
    copy only recognized ``Medium``, so PEC, CustomMedium and non-dispersive anisotropic media went
    through multi-frequency sampling); they are now merged into this one.
    """
    OK = ("Medium", "PECMedium", "CustomMedium", "AnisotropicMedium",
          "CustomAnisotropicMedium")
    try:
        meds = list(getattr(sim.scene, "mediums", None) or [])
        if not meds:
            return False
        for m in meds:
            # an anisotropic medium has to be checked component by component
            subs = list((getattr(m, "components", None) or {}).values()) or [m]
            for s in subs:
                if is_a(s, "DispersiveMedium"):
                    return False
                if type(s).__name__ not in OK:
                    return False
                c = getattr(s, "conductivity", None)
                if c is None:
                    continue
                v = np.asarray(getattr(c, "values", c))
                if v.size and np.any(v != 0.0):
                    return False
        return True
    except Exception:
        return False


def monitor_freqs(sim: td.Simulation) -> list[np.ndarray]:
    """The ``freqs`` of each monitor (float64, at least 1-D), in monitor order; monitors without
    frequencies (time-domain monitors, empty arrays) are not in the list. The four places that
    collect monitor frequencies all share this one."""
    out = []
    for mon in sim.monitors:
        f = getattr(mon, "freqs", None)
        if f is None:
            continue
        arr = np.atleast_1d(np.asarray(f, dtype=np.float64))
        if arr.size:
            out.append(arr)
    return out


def _second_freq(sim: td.Simulation, freq: float) -> float:
    """The second probe frequency used to detect dispersion: the one in the monitor band furthest
    from ``freq``.

    With a single-frequency monitor, fall back to ``0.9*freq``. As long as the two frequencies
    differ, a pure conductor gives exactly the same σ at both.
    """
    for arr in monitor_freqs(sim):
        far = float(arr[int(np.argmax(np.abs(arr - freq)))])
        if abs(far - freq) > 1e-9 * freq:
            return far
    return 0.9 * freq


def reference_freq(sim: td.Simulation) -> float | None:
    """The reference frequency for sampling ε: the median of the monitor frequencies if there is
    one, otherwise the freq0 of the source."""
    for f in monitor_freqs(sim):
        return float(f[len(f) // 2])
    if sim.sources:
        return waveform.central_frequency(sim.sources[0].source_time)
    # Last resort: midpoint of the Simulation's own frequency range (tidy3d derives that range from
    # the sources and the monitors)
    try:
        fr = sim.frequency_range
        if fr and all(np.isfinite(fr)) and fr[1] > 0:
            return 0.5 * float(fr[0] + fr[1])
    except (AttributeError, TypeError, ValueError):
        pass
    return None


def media_structures(sim: td.Simulation) -> list:
    """The structure list used when enumerating by medium type: ``Medium2D`` has already been
    replaced by its equivalent volumetric structure.

    ``sim.volumetric_structures`` is the conversion the tidy3d client ships: ``Medium2D`` →
    ``AnisotropicMediumFromMedium2D`` (the residues and conductivity of the in-plane components are
    scaled by 1/dl and weighted-averaged with the neighboring medium, the normal component takes
    the neighbor on the + side), with the geometry snapped to ``sim.grid``. Both paths of
    ``sim.epsilon`` (point sampling and extras subpixel) use these structures internally, so the
    whitelist, the weight columns and the pole table have to look at the same ones to stay
    consistent with the ε query. With no Medium2D present, ``sim.structures`` is returned
    unchanged.

    **The grid must come from the original sim**: AutoGrid computes a different grid for the
    converted structures, so ``sim`` must never be replaced wholesale by the converted version.
    """
    return [s for s in sim.volumetric_structures if not is_lossy_metal(s.medium)]


def refuse_unsupported(sim: td.Simulation) -> None:
    """Three classes of material that have to fail closed.

    1. **Time-varying / nonlinear**: ``modulation_spec`` and ``nonlinear_spec`` are separate fields
       on ``Medium`` and **do not show up in the values ``sim.epsilon`` returns** (which only give
       one instant at one linearization point), so looking at ε cannot find them and the fields
       have to be inspected explicitly. What scene/modulation.py and scene/nonlinear.py can read
       is let through; anything else raises loudly.
    2. **Anything that is not a plain ``Medium``**: decided by **exact type**, not ``isinstance``.
       ``LossyMetalMedium`` inherits from ``Medium`` and carries its own ``.conductivity``, so duck
       typing would let it through, while Tidy3D treats it with a surface impedance boundary
       (Leontovich SIBC) rather than a volumetric σ, and we would then run it with a completely
       wrong model. The same check catches dispersive and various special media along the way.
       ``AnisotropicMedium`` (a diagonal tensor) goes through the same whitelist **component by
       component**; ``FullyAnisotropicMedium`` (full tensor, including the antisymmetric σ of a
       gyrotropic medium) goes down the staircased entry table of :func:`tensor_entries`.
    3. **Lossy + subpixel**: see :func:`eps_and_sigma`. The averaged complex ε no longer satisfies
       ``Im ∝ 1/ω``, and there is no evidence for which convention the reference implementation
       uses for the equivalent σ in the time domain.

    ``Medium2D`` is first converted by :func:`media_structures` into its equivalent volume
    (diagonal anisotropic + PoleResidue) and only then passed through the whitelist here; an
    unrecognized type inside the equivalent volume still raises.
    """
    labels = _labels(sim)
    _refuse_nonlinear_and_modulation(labels)
    _refuse_exotic_types(labels)


def _labels(sim: td.Simulation) -> list[tuple[str, object]]:
    """``[(name, medium)]``: every structure (Medium2D already converted) plus the background."""
    labels = [(f"structures[{i}]", st.medium)
              for i, st in enumerate(media_structures(sim))]
    labels.append(("background medium", sim.medium))
    return labels


def _refuse_nonlinear_and_modulation(labels: list) -> None:
    """Time-varying and nonlinear media: what scene/modulation.py and scene/nonlinear.py can read
    is let through, everything else raises there."""
    from openem.scene import modulation as _modulation, nonlinear as _nonlinear

    for name, m in labels:
        _modulation.refuse_unsupported_spec(name, m)
        _nonlinear.refuse_unsupported_spec(name, m)


#: The exact scalar medium types that are allowed: the non-dispersive Medium, plus the few that
#: reduce to PoleResidue (including spatial Custom dispersion) and CustomMedium. Still decided by
#: **exact type**, not isinstance: ``LossyMetalMedium`` inherits from ``Medium`` and carries its
#: own ``.conductivity``, so duck typing would let it through, while it stands for a surface
#: impedance boundary (Leontovich) rather than a volumetric σ. That kind never gets here:
#: :func:`media_structures` leaves it out, and it is handled with the perfect conductors. One that
#: is ``penetrable`` does, and is the conductive medium it inherits from.
ALLOWED_SCALAR = ("Medium", *_poles.DISPERSIVE, *_poles.CUSTOM_DISPERSIVE, "CustomMedium")


def _refuse_exotic_types(labels: list) -> None:
    """Pass the whitelist :data:`ALLOWED_SCALAR` by exact type. A **structure** may also be a
    PECMedium (staircased, E identically 0), but the background may not be PEC: E would be
    identically 0 over the whole domain, leaving nothing to solve."""
    exotic = []
    for name, m in labels:
        if name_of(m) in ANISOTROPIC:
            for ax, part in zip(("xx", "yy", "zz"), medium_parts(m)):
                if name_of(part) not in ALLOWED_SCALAR:
                    exotic.append(
                        f"{name} is an AnisotropicMedium whose {ax} component is "
                        f"{type(part).__name__}")
        elif name_of(m) == "FullyAnisotropicMedium":
            continue  # full tensor: staircased entries (tensor_entries), structure or background
        elif is_pec_like(m) and name != "background medium":
            continue  # PEC on a structure: staircased mask
        elif is_pec_like(m) or name_of(m) not in (*ALLOWED_SCALAR, "LossyMetalMedium"):
            exotic.append(f"{name} is a {type(m).__name__}")
    if exotic:
        raise NotImplementedError(
            "only td.Medium (optionally with conductivity), td.PECMedium on a structure, "
            "dispersive media that reduce to PoleResidue "
            f"({', '.join(_poles.DISPERSIVE)}), "
            "td.FullyAnisotropicMedium (full tensor, staircased), and td.AnisotropicMedium whose "
            "diagonal components are of those types are supported: "
            + "; ".join(exotic[:3])
        )



def reference_freq_pair(sim: td.Simulation) -> tuple[float, float]:
    """``(reference frequency, the second frequency used to detect dispersion)``.

    Raises:
        ValueError: no reference frequency can be obtained, which makes it impossible to tell
            whether the material is lossy.
    """
    freq = reference_freq(sim)
    if freq is None:
        raise ValueError(
            "no reference frequency can be taken from the scene, cannot judge material loss")
    return freq, _second_freq(sim, freq)


def epsilon_and_sigma(
    sim: td.Simulation, cut=None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray | None],
           dict[str, np.ndarray] | None]:
    """``(real part of ε, σ, PEC mask)`` at the three Yee component positions.

    ``cut``: what the surfaces of perfect conductors cut, where they have the conformal
    treatment (:func:`openem.scene.conformal.cut`). An E component whose edge is cut is then
    conducting only when nothing of the edge is outside the conductor, and keeps its ε
    otherwise.

    With PEC present the query splits in two, taking the best of each (both copies keep the grid
    pinned):

    - **ε** comes from :func:`pec_free_sim` (PEC structures deleted): the subpixel averaging
      between media is kept exactly as it was, and no pec_val or mixed value gets in;
    - **the mask** comes from :func:`conducting` (point sampling on the complete sim, beside
      every component): the conducting cells are recorded as flat indices for that component,
      and structure priority is handled by tidy3d's own sampling.

    Masked cells are refilled with 1.0 in the ε array and 0 in σ: E is identically 0 on those
    cells so their values never reach the physics, and a constant keeps the downstream consumers
    (the 1D background of TFSF, the PML coefficients, the energy weighting) clean.

    Returns:
        ``(eps, sigma, pec)``; ``pec`` is None when there is no PEC structure.

    Raises:
        ValueError: no reference frequency can be obtained, which makes it impossible to tell
            whether the material is lossy.
        NotImplementedError: a dispersive material, or the "lossy + subpixel" combination whose
            convention is not settled yet.
    """
    freq, freq2 = reference_freq_pair(sim)
    pec_here = has_pec(sim)
    sim_eps = as_solved(sim)
    eps: dict[str, np.ndarray] = {}
    sigma: dict[str, np.ndarray | None] = {}
    for i, key in enumerate(E_KEYS):
        eps[key], sigma[key] = eps_and_sigma(sim_eps, COORD_KEYS[i], freq, freq2)
        if np.any(eps[key] <= PEC_EPS_THRESHOLD):
            raise AssertionError(
                f"eps_{key} still contains pec_val cells; the query convention of the PEC-free "
                "copy is wrong")
    return eps, sigma, (take_conductors(sim, eps, sigma, freq, cut) if pec_here else None)


def take_conductors(sim: td.Simulation, eps: dict, sigma: dict, freq: float | None = None,
                    cut=None) -> dict[str, np.ndarray]:
    """The conducting cells per component as flat indices, by :func:`conducting` on the complete
    simulation; ``eps`` and ``sigma`` get 1 and 0 there (see :func:`epsilon_and_sigma`, also for
    ``cut``)."""
    copy = pec_point_sample_sim(sim)
    pec = {}
    masks = (conducting_edges(copy, freq) if cut is None
             else [cut.take(i, conducting(copy, COORD_KEYS[i], freq)) for i in range(3)])
    for key, mask in zip(E_KEYS, masks):
        eps[key] = np.where(mask, 1.0, eps[key])
        if sigma[key] is not None:
            sigma[key] = np.where(mask, 0.0, sigma[key])
        pec[key] = np.flatnonzero(mask.ravel()).astype(np.int64)
    return pec
