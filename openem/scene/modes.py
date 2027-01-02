# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""ModeMonitor: project the fields on a plane onto guided modes.

This runs on **the same machinery** as the far-field projection (``scene/projection.py``): the
solver only has to compute the phasors on the plane, and the mode decomposition is left to the
local ``ModeSolver`` plus ``ModeSolverData.outer_dot``. Three measurements justify doing it
this way:

* the local ModeSolver's ``n_eff`` is **bitwise identical** to Tidy3D's (1e-14 at worst) across
  several examples and across many frequencies and modes, so the mode profiles can be computed
  locally without any difference in convention
* modes are normalized to **unit power** (``ModeSolverData.flux == 1``), so the absolute
  amplitude rests on something
* ``outer_dot(..., bidirectional=True)`` gives the mode amplitudes in both directions directly

So there is no physics in this file, only wrapping our phasors into a ``td.FieldData`` and
feeding them in.
"""

from __future__ import annotations

import contextlib as _ctx
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from openem import knobs, waveform
from openem.cpml import C_0
from openem.grid import cyclic_axes, normal_axis, transverse_axes
from openem.model import MODE_PLANE_SUFFIX
from openem.scene._util import sign_of, source_plane, upstream_h_index
from openem.scene.cache import atomic_write, cache_root, hash_data_arrays
from openem.scene import beams, guided, waves
from openem.scene.kinds import is_a, is_own, library
from openem.units import UM

if TYPE_CHECKING:
    import tidy3d as td

    from openem.model import ModeSource, Tilt

#: Name suffix of the expanded FieldMonitor (the value lives in model.MODE_PLANE_SUFFIX, which
#: td_readout refers to as well).
PLANE_SUFFIX = MODE_PLANE_SUFFIX


def is_mode_monitor(mon) -> bool:
    """Whether this is a ``td.ModeMonitor``, or one that gives the impedances of its modes too.

    Tested by class name rather than with ``isinstance``: ``ModeSolverMonitor`` belongs to the
    same family but means something different (it stores the mode profiles themselves, not the
    decomposed amplitudes) and will have to be handled separately later.
    """
    return type(mon).__name__ in ("ModeMonitor", "MicrowaveModeMonitor")


def check_impedance_paths(mon) -> None:
    """The mode solver of Tidy3D works out the impedances of modes from the paths of a
    ``CustomImpedanceSpec``; it leaves the search for the paths, and the terminals of a line, to
    its service."""
    specs = getattr(mon.mode_spec, "impedance_specs", None)
    specs = specs if isinstance(specs, (tuple, list)) else [specs]
    if type(mon.mode_spec).__name__ != "MicrowaveModeSpec" or any(
            s is not None and type(s).__name__ != "CustomImpedanceSpec" for s in specs):
        raise NotImplementedError(
            f"{type(mon).__name__} {mon.name}: its MicrowaveModeSpec needs impedance_specs that are "
            "None or a CustomImpedanceSpec, with the paths of the voltage and the current; "
            "automatic paths and terminal modes are not supported yet")


def plane_monitor(mon) -> td.FieldMonitor:
    """ModeMonitor -> a ``FieldMonitor`` recording all six components on its plane.

    ``colocate=True``: the mode overlap integral needs E and H evaluated at the same point.
    Profiles at the Yee positions are the form needed for **injection**, not here.

    Planarity is not checked here; that is left to upstream, since Tidy3D itself rejects a
    volumetric ModeMonitor (pinned down by
    tests/test_modes.py::test_tidy3d_itself_rejects_volume_mode_monitor).
    """
    return library(mon).FieldMonitor(
        center=mon.center, size=mon.size, freqs=mon.freqs,
        name=mon.name + PLANE_SUFFIX, colocate=True, apodization=mon.apodization)


def mode_solver(sim: td.Simulation, mon, direction: str = "+", colocate: bool = True):
    """Tidy3D's ``ModeSolver`` for the plane of a mode monitor.

    It solves on **this sim**, so the medium, the grid and the frequencies all match the main
    simulation; that is the precondition for the local solver agreeing with Tidy3D's.
    """
    from tidy3d.plugins.mode import ModeSolver

    return ModeSolver(
        simulation=sim,
        plane=library(mon).Box(center=mon.center, size=mon.size),
        mode_spec=mon.mode_spec,
        freqs=tuple(float(f) for f in np.atleast_1d(mon.freqs)),
        direction=direction,
        colocate=colocate,
    )


def mode_solver_data(sim: td.Simulation, mon):
    """Solve for the modes on the monitor plane.

    The mode basis depends only on (grid + medium + mode spec + frequency) and not on the
    solution, yet it used to be re-solved on every injection (51 s for a single GroupDelay
    monitor). It is cached to disk under a hash of the solver; OPENEM_MODE_CACHE=0 turns the
    cache off.

    Where the mode specification solves at fewer frequencies than the monitor has
    (``interp_spec``), the modes come back at those of the monitor, interpolated.
    """
    return _at_all_freqs(cached_solve(mode_solver(sim, mon)), mon)


def backward_modes(sim, mon):
    """The backward modes on the plane of a mode monitor for :func:`amplitudes`, or None where they
    follow from the forward ones."""
    if not mon.mode_spec.angle_theta:
        return None
    if not getattr(mon, "conjugated_dot_product", True):
        raise NotImplementedError(
            f"{mon.name}: conjugated_dot_product=False needs a waveguide normal to the plane "
            "(mode_spec.angle_theta=0)")
    return _at_all_freqs(cached_solve(mode_solver(sim, mon, "-")), mon)


def _at_all_freqs(md, mon):
    n = np.atleast_1d(np.asarray(mon.freqs)).size
    return md if md.n_complex.sizes["f"] == n else md.interpolated_copy


def stored_profiles(sim: td.Simulation, mon, md) -> dict:
    """The mode profiles that a mode monitor is asked to keep (``store_fields_direction``), as
    the fields of its data; nothing when it is not. ``md`` are the modes of
    :func:`mode_solver_data`."""
    direction = getattr(mon, "store_fields_direction", None)
    if direction is None:
        return {}
    if direction != "+" or not mon.colocate:
        md = _at_all_freqs(cached_solve(mode_solver(sim, mon, direction, mon.colocate)), mon)
    return {name: getattr(md, name) for name in (
        "Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "symmetry", "symmetry_center", "grid_expanded")}


@_ctx.contextmanager
def _memo_eps(sim: td.Simulation):
    """In a non-dispersive scene, recomputing the subpixel permittivity at every frequency point
    of a mode solve is redundant (tidy3d_extras starts one gencoeffs subprocess per frequency at
    ~1 s each; the 201-frequency mode monitor of EffectiveIndexApproximation had still not
    finished after 3 h). When every medium is a Medium or a PECMedium,
    SubpixelSimulation._get_epsilon is memoized on (subpixel scheme, input file prefix) with the
    frequency ignored; dispersive media are left as they are."""
    meds = [sim.medium] + [st.medium for st in sim.structures]
    if any(type(m).__name__ not in ("Medium", "PECMedium") for m in meds):
        yield
        return
    try:
        from tidy3d_extras import subpixel as _sp
    except Exception:
        yield
        return
    cls = _sp.SubpixelSimulation
    orig = cls.__dict__.get("_get_epsilon")
    if orig is None:
        yield
        return
    cache: dict = {}
    fn = orig.__func__ if isinstance(orig, (classmethod, staticmethod)) else orig

    def memo(klass, freq, subpixel_scheme, input_file_name_prefix, tmp_path):
        key = (repr(subpixel_scheme), str(input_file_name_prefix))
        if key not in cache:
            cache[key] = tuple(fn(klass, freq, subpixel_scheme, input_file_name_prefix, tmp_path))
        return tuple(cache[key])

    cls._get_epsilon = classmethod(memo)
    try:
        yield
    finally:
        cls._get_epsilon = orig


#: Public name: nb.backend uses it too when solving modes locally (the old name ``_memo_eps``
#: is kept).
memo_eps = _memo_eps


def _own_averaging(sim) -> bool:
    """Whether a mode solve on ``sim`` (a simulation, or a mode solver carrying one) is to see
    OpenEM's own subpixel-averaged permittivity."""
    from openem.scene import subpixel as _subpixel

    sim = getattr(sim, "simulation", sim)
    return bool(getattr(sim, "subpixel", False)) and _subpixel.averaging() == "native"


def averaging_tag(sim) -> str:
    """What a mode cache key carries besides the solver: whose subpixel averaging the modes were
    solved on. Empty for tidy3d's own, so that existing caches keep their keys; with OpenEM's
    averaging, its version, so that the two never answer for each other."""
    if not _own_averaging(sim):
        return ""
    from openem.scene import geometry as _geometry

    return "|" + _geometry.VERSION


def _averaged_on(sim: td.Simulation, grid, key: str, freq, places: dict):
    """OpenEM's averaged permittivity of one field component at the Yee positions of ``grid``, a
    part of the simulation grid. None when a position of it is not one of the simulation grid.

    ``places`` keeps where the positions are, which is the same at every frequency."""
    from openem.scene import media as _media

    slot = (id(sim), id(grid), key)
    if slot not in places:
        whole = sim.grid[key]
        shape = tuple(np.atleast_1d(getattr(whole, a)).size for a in "xyz")
        # the two objects are kept as well, so that no other one can take over their id
        places[slot] = (_media.grid_indices(sim, grid, key), shape, sim, grid)
    index, shape = places[slot][:2]
    if index is None:
        return None
    full = _media.epsilon_complex(sim, key, freq)
    return full[np.ix_(*index)] if full.shape == shape else None


def _tensorial(sim) -> bool:
    """Whether a medium of the simulation has permittivity components off the diagonal."""
    optical = (medium.optical if is_a(medium, "MultiPhysicsMedium") else medium
               for medium in sim.scene.mediums)
    return any(is_a(medium, "FullyAnisotropicMedium") for medium in optical)


@_ctx.contextmanager
def own_eps():
    """Let tidy3d's local mode solver see OpenEM's own subpixel averaging, when that is the
    averaging in use (:func:`openem.scene.subpixel.averaging`); otherwise nothing changes.

    The mode solver asks the simulation for the permittivity on the part of the grid around its
    plane. Left alone, tidy3d answers with point sampling there, so a mode would be solved on a
    staircased cross-section while the fields propagate on an averaged one: the source profile,
    the monitor basis and the effective index would belong to a slightly different waveguide.
    Within the scope the three diagonal components are read out of the same arrays the time
    stepping uses (:func:`openem.scene.media.epsilon_complex`). The off-diagonal components stay
    as tidy3d gives them; it is asked for them only where a medium has any. If a queried position
    is not a position of the simulation grid, or the averaging refuses a medium, the
    point-sampled values are kept and a line says so.
    """
    from openem.scene import subpixel as _subpixel

    if _subpixel.averaging() != "native":
        yield
        return
    from tidy3d.components.mode.mode_solver import ModeSolver as _Solver

    orig = _Solver._get_epsilon
    places: dict = {}
    told: set = set()

    def get_epsilon(solver, freq):
        sim = solver.simulation
        if not bool(getattr(sim, "subpixel", False)):
            return orig(solver, freq)
        try:
            parts = [_averaged_on(sim, solver._solver_grid, key, freq, places)
                     for key in ("Ex", "Ey", "Ez")]
            why = "its plane is not on the simulation grid"
        except NotImplementedError as exc:
            parts, why = [None], str(exc)[:120]
        if any(part is None or part.shape != parts[0].shape for part in parts):
            if why not in told:
                told.add(why)
                print(f"[openem] mode solve: point-sampled permittivity kept ({why})")
            return orig(solver, freq)
        out = (np.array(orig(solver, freq)) if _tensorial(sim)
               else np.zeros((9, *parts[0].shape), dtype=np.complex128))
        for index, part in zip((0, 4, 8), parts):
            out[index] = part
        return out

    _Solver._get_epsilon = get_epsilon
    try:
        with _subpixel.local_subpixel(True):
            yield
    finally:
        _Solver._get_epsilon = orig


@_ctx.contextmanager
def one_blas_thread():
    """Within the scope, BLAS works with one thread. The dense matrices of a mode solve are tiny,
    and a BLAS that starts one thread per core spends its time on waking them: with 32 threads a
    solve took 21 times the processor time of one thread, and in a container that shows more cores
    than it may use everything else waits as well."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        yield
        return
    with threadpool_limits(1, user_api="blas"):
        yield


def solved(solver):
    """``solver.solve()`` on the permittivity that the time stepping uses."""
    with _memo_eps(solver.simulation), own_eps(), one_blas_thread():
        return solver.solve()


def cache_file(key: str, default_dir=None):
    """Where the mode cache keeps ``key``: ``{key}.hdf5`` under ``OPENEM_MODE_CACHE_DIR`` (falling
    back to ``default_dir``, then to ``cache_root/modes``), a folder that is made if need be."""
    import pathlib
    cdir = knobs.env("MODE_CACHE_DIR")
    if cdir is None:                 # unset: caller's default, else cache/modes (None in KNOBS)
        cdir = str(default_dir if default_dir is not None else cache_root() / "modes")
    cdir = pathlib.Path(cdir)
    cdir.mkdir(parents=True, exist_ok=True)
    return cdir / f"{key}.hdf5"


def disk_cached(key: str, solve, load, default_dir=None, miss_note: str = "solve and write out"):
    """The skeleton of the mode cache (shared by :func:`cached_solve` here and by
    ``_mode_solver_data`` / ``_mode_simulation_data`` in nb.backend; all three used to carry
    their own copy).

    ``OPENEM_MODE_CACHE=0`` calls ``solve`` directly; otherwise it looks for
    :func:`cache_file` (and waits for it if :mod:`openem.scene.mode_ahead` is solving it): on a
    hit it calls ``load(path)``, on a miss it calls ``solve`` and writes the result out atomically
    (``cache.atomic_write``, ``{key}.<pid>.part.hdf5`` then renamed). **The key is computed by the
    caller**: :func:`mode_cache_key` on the scene side,
    ``sha1(_sim_cache_key(...))[:20]`` on the nb side. Both algorithms stay as they are, so
    existing mode caches still hit.

    The mode basis cache is on by default. It grows fast: on 2026-09-06 it piled up to 120 GB in
    a single day and filled the workspace quota, so clear cache/modes first when disk is tight.
    """
    from openem.scene import mode_ahead
    if knobs.env("MODE_CACHE") == "0":
        return solve()
    fp = cache_file(key, default_dir)
    mode_ahead.wait(fp)
    if fp.exists():
        print(f"[openem] mode cache hit {key}")
        return load(str(fp))
    print(f"[openem] mode cache miss {key}, {miss_note}")
    data = solve()
    atomic_write(fp, lambda tmp: data.to_file(str(tmp)))     # {key}.<pid>.part.hdf5 then renamed
    return data


def mode_cache_key(solver) -> str:
    """Cache key of the scene-side ``ModeSolver``: ``sha1(solver.json ‖ spatial arrays)[:20]``.

    The json does not contain DataArray values (CustomMedium pixels and so on), so changing only
    the pixels leaves the JSON identical: AutoGrid follows the pixels while the mode basis hits
    the stale cache, and `_place` then reports that the coordinates do not match the grid (seen
    with a 4x4 pixel gradient probe). The arrays are fed into the hash separately, as in
    media._eps_cache_key.
    """
    import hashlib
    _h = hashlib.sha1(solver.json().encode())
    hash_data_arrays(solver.simulation, _h)
    _h.update(averaging_tag(solver).encode())      # empty unless OpenEM's own averaging is in use
    return _h.hexdigest()[:20]


def _load_mode_solver_data(path: str, impedances: bool):
    import tidy3d as td
    return (td.MicrowaveModeSolverData if impedances else td.ModeSolverData).from_file(path)


def cached_solve(solver):
    """``ModeSolver.solve`` with a disk cache, written out under :func:`mode_cache_key`.

    The mode basis depends only on (grid + medium + mode spec + frequency). Three places share
    it: the monitor basis, the ModeSource profile and the broadband mismatch check. Only the
    monitor path used to be cached, so every repeat run re-solved the source's modes from
    scratch (of order 30 minutes on a 1.17e8-cell sim).
    """
    from openem.scene import media, subpixel
    if media.has_tensor(solver.simulation) and subpixel._extras_features() is not None:
        # the client solves modes of such media with the add-on only, and only while it is
        # switched on; the averaging it brings along leaves these media alone
        with subpixel.local_subpixel(True):
            return _cached_solve(solver)
    return _cached_solve(solver)


def _cached_solve(solver):
    # The mode basis cache is on by default (OPENEM_MODE_CACHE=0 turns it off).
    if knobs.env("MODE_CACHE") != "0":
        try:
            return disk_cached(
                mode_cache_key(solver), lambda: solved(solver), lambda path: _load_mode_solver_data(
                    path, hasattr(solver.mode_spec, "impedance_specs")))
        except Exception as e:
            print(f"[openem] mode cache unavailable ({type(e).__name__}), solving directly")
    return solved(solver)


def _turned_round(md):
    """The backward modes of a guide normal to the plane, from the forward ones: H the other way, and
    what the interpolation along the normal does to E and to H for a wave that goes the other way.
    None where the plane lies on a grid line or half way between two: these two factors are real
    there, and the difference of two integrals gives the same (:func:`amplitudes`)."""
    factors = {name: getattr(md, name, 1.0) for name in ("grid_primal_correction", "grid_dual_correction")}
    if max(np.abs(np.imag(np.asarray(f))).max() for f in factors.values()) < 1e-9:
        return None
    return md.updated_copy(**{name: -getattr(md, name) for name in ("Hx", "Hy", "Hz")},
                           **{name: np.conj(f) for name, f in factors.items()})


def amplitudes(md, data: td.FieldData, conjugate: bool = True, back=None) -> dict:
    """Fields on a plane -> amplitudes in both directions of the modes ``md``
    (:func:`mode_solver_data`).

    Returns:
        ``{"+": (num_modes, nf), "-": (num_modes, nf)}``, complex.

    ``outer_dot`` itself **does not separate the directions**; the two settings give two
    different overlap integrals (``monitor_data.py:1447``)::

        bidirectional=True   ->  ¼∫(E₀*×H₁ + H₀*×E₁)·dS
        bidirectional=False  ->  ½∫(E₀*×H₁)·dS

    Write the field as ``a₊·(E,H) + a₋·(E,-H)`` (the backward mode flips the tangential H and
    leaves the tangential E alone) and substitute::

        ¼∫(E₀*×H₁ + H₀*×E₁) = a₊
        ½∫(E₀*×H₁)          = a₊ - a₋

    so ``a₋`` follows from the difference of the two. **There is no adjustable factor**: the
    modes are normalized to unit power (``ModeSolverData.flux == 1``) and the fields by
    :func:`projection.normalization`.

    With ``conjugate=False`` the first factor of the integrals is ``E₀`` instead of ``E₀*``, the
    product in which the modes of a lossy guide are orthogonal. A mode of unit power is not of
    unit length in it, so the amplitudes are divided by its product with itself.

    ``back`` holds the backward modes where they are not the others with H turned round: in a
    guide that leaves the plane at an angle (:func:`backward_modes`), and on a plane between two
    grid lines (:func:`_turned_round`). There the difference of the integrals would show up to
    5e-3 of a forward wave as a backward one (quarter of a cell off a line, .55 rad per cell).
    """
    if back is None and conjugate:
        back = _turned_round(md)
    fwd = md.outer_dot(data, conjugate=conjugate, bidirectional=True)
    diff = md.outer_dot(data, conjugate=conjugate, bidirectional=False)
    if not conjugate:
        length = md.dot(md, conjugate=False).transpose("f", "mode_index").data
        dims = [d for d in fwd.dims if d.startswith("mode_index")]
        fwd = fwd.transpose("f", *dims) / length
        diff = diff.transpose("f", *dims) / length
    dim = "mode_index_0" if "mode_index_0" in fwd.dims else "mode_index"

    def _np(a):
        return np.asarray(a.transpose(dim, "f").data, dtype=np.complex128)

    a_fwd = _np(fwd)
    if back is not None:
        # a backward mode carries -1 W through the plane
        return {"+": a_fwd, "-": -_np(back.outer_dot(data, conjugate=conjugate, bidirectional=True))}
    return {"+": a_fwd, "-": a_fwd - _np(diff)}

#: Sign of the half-cell phase. The incident plane of H sits half a cell **upstream** of the
#: source plane (at ks-½ for propagation along +x), and the mode field there leads the source
#: plane by a phase of β·dl/2. The sign was **fixed by measurement**, the criterion being
#: directionality in a uniform waveguide (the backward amplitude should be ~1e-8). Getting the
#: direction wrong does not diverge, it only lifts the backward amplitude to the 1e-2 range,
#: which is a silent error.
HALF_CELL_SIGN = -1.0


def _half_cell_sign() -> float:
    """:data:`HALF_CELL_SIGN`; ``OPENEM_HALF_CELL_SIGN`` is a measurement back door, read on
    demand and warned about every time a source is built (it used to be read and printed at
    import time, which gave the import side effects)."""
    sign = knobs.env("HALF_CELL_SIGN")
    if sign is None:                 # unset (None in KNOBS: branch on set/unset, not on value)
        return HALF_CELL_SIGN
    import sys as _sys
    print("!! OPENEM_HALF_CELL_SIGN overridden by an environment variable: this is a "
          "measurement back door, the physics it produces cannot be trusted",
          file=_sys.stderr)
    return float(sign)


def _disc_on() -> bool:
    """Whether the mode source is injected with the **fully discrete** (Yee + leapfrog)
    eigenmode rather than the continuous Maxwell mode.

    ``OPENEM_MODESRC_DISC=0`` falls back to the old behavior (solve the mode at ω, use the
    analytic β for the half-cell phase). The environment variable is read every time a source is
    built, so a probe can compare on against off within a single process.
    """
    return knobs.env("MODESRC_DISC") != "0"


def _freq_eff(f: float, dt: float) -> float:
    """Equivalent frequency of the centered time difference.

    In leapfrog, ``∂/∂t`` acting on ``e^{iωt}`` gives not ``iω`` but ``i·2 sin(ω dt/2)/dt``. So
    the mode the discrete scheme really supports is the one you get by solving the continuous
    mode problem at ``ω̃ = 2 sin(ω dt/2)/dt``.
    """
    om = 2.0 * np.pi * f
    return float(np.sin(om * dt / 2.0) / (np.pi * dt))


def _k_num(beta: float, dl: float) -> float:
    """Numerical wavenumber of the centered spatial difference.

    On the Yee grid ``∂/∂x`` gives ``-i·2 sin(k Δ/2)/Δ``, so the β the transverse operator sees
    is ``2 sin(k Δ/2)/Δ``. That is the quantity ModeSolver returns, and this inverts it to
    recover the ``k`` that actually advances on the grid. The half-cell phase has to use it:
    using the analytic beta is off by a phase of ``(k*Delta)^3/48 * (...)``, which turns directly into
    backward leakage in the TF/SF.
    """
    s = beta * dl / 2.0
    if not (-1.0 < s < 1.0):
        # fewer than ~3.2 cells per wavelength: the discrete scheme has no such propagating
        # mode at all, so fall back to the analytic value
        return float(beta)
    return float(2.0 * np.arcsin(s) / dl)


def _solve_plane(sim: td.Simulation, src, ax: int) -> td.Box:
    """The plane used for the mode solve and for injection.

    The ``src.size`` the user gives usually boxes in only the main part of the mode field
    (typically ``3×w_wg × 5×t_wg`` in the validation set). ModeSolver puts PEC on the boundary
    of that box, so what it solves for is the mode **as modified by the box**: both its β and
    its profile differ from the true mode of the open waveguide by O(the residual field at the
    box edge). Used as the TF/SF incident field, the backward component of that difference is a
    floor **independent of resolution** (measured at -81.5 dB for a 1.5×1.1 µm box and -99.0 dB
    for a 2.0×1.6 µm box).

    ``OPENEM_MODESRC_PAD`` gives the number of µm to grow outward (each of the two tangential
    axes grows by that much, clipped to the simulation domain). The default 0 keeps the old
    behavior bitwise.
    """
    pad = float(knobs.env("MODESRC_PAD"))
    center, size = list(src.center), list(src.size)
    if pad > 0:
        for a in range(3):
            # leave the normal axis alone, along with an axis that already fills the domain
            # (inf) and the axis flattened out in a 2D simulation
            if a == ax or not np.isfinite(size[a]) or size[a] <= 0:
                continue
            lo = max(center[a] - size[a] / 2 - pad, sim.center[a] - sim.size[a] / 2)
            hi = min(center[a] + size[a] / 2 + pad, sim.center[a] + sim.size[a] / 2)
            center[a], size[a] = 0.5 * (lo + hi), hi - lo
    return library(src).Box(center=center, size=size)


def _place(prof, coords, grid, axis_kind: tuple[str, str],
           tangs: tuple[int, int] = (1, 2)) -> np.ndarray:
    """Place the 2D profile from the mode box into the whole transverse plane, zero outside the
    box.

    ``tangs`` are the axis numbers of the two tangential axes (in cyclic order), and
    ``axis_kind`` says whether the component sits on the grid lines (``"edge"``) or at the cell
    centers (``"center"``) along each of them.
    **Matching is exact, by coordinate**, with no index arithmetic: the mode box covers only
    part of the transverse plane and its boundary need not line up with the grid (measured on
    ModalSourcesMonitors, whose source center x=-2.0 lands on the grid line -1.98889). A failed
    match raises: being off by one cell is a silent physical error.
    """
    n1, n2 = grid.axes[tangs[0]].n, grid.axes[tangs[1]].n
    out = np.zeros((n1, n2), dtype=np.complex128)
    prof = np.asarray(prof)
    idx = []
    keep = []
    for a, (kind, n) in zip(tangs, zip(axis_kind, (n1, n2))):
        want = np.asarray(coords[a], dtype=np.float64) * UM
        if n == 1:
            # 2D simulation (the axis has a single cell): ModeSolver returns the coordinates of
            # the folded plane (a scene with z size 0 returns z=0 for all of them) and does not
            # distinguish Yee center from edge. The field is uniform along that axis, so it goes
            # into the single cell there is; more than one point means this is not the folded
            # axis, and it still raises.
            if want.size != 1:
                raise ValueError(
                    f"{'xyz'[a]} axis has a single cell (2D simulation), but the mode profile "
                    f"supplied {want.size} coordinate points.")
            idx.append(np.zeros(1, dtype=np.int64))
            keep.append(np.ones(1, dtype=bool))
            continue
        tol = 1e-3 * float(np.min(grid.axes[a].dl))
        have = grid.axes[a].edges[:-1] if kind == "edge" else grid.axes[a].centers
        # ModeSolver's plane grid carries one extra layer beyond each domain boundary (measured
        # on MoS2Waveguide: 826 points along y against 824 grid cells; edge-type components also
        # carry the outermost boundary line). There is no Yee component to inject at those
        # positions, so they are trimmed; points inside the range still have to match exactly.
        inside = (want >= have[0] - tol) & (want <= have[-1] + tol)
        want_in = want[inside]
        if want_in.size == 0:
            raise ValueError(f"every {'xyz'[a]} coordinate of the mode profile lies outside "
                             "the grid domain.")
        j = np.searchsorted(have, want_in)
        j = np.clip(j, 1, have.size - 1)
        j = np.where(np.abs(have[j - 1] - want_in) <= np.abs(have[np.minimum(j, have.size - 1)] - want_in),
                     j - 1, np.minimum(j, have.size - 1))
        err = float(np.max(np.abs(have[j] - want_in)))
        if err > tol:
            raise ValueError(
                f"the {'xyz'[a]} coordinates of the mode profile do not match the grid's "
                f"{kind}: largest difference {err / UM:.3e} µm > tolerance "
                f"{tol / UM:.3e} µm. Being off by one cell is a silent physical error and "
                "cannot be let through.")
        if np.unique(j).size != j.size:
            raise ValueError(
                f"two points fall on the same grid index along {'xyz'[a]} of the mode profile: "
                f"{j.size} points occupy only {np.unique(j).size} cells. "
                "np.ix_ would overwrite them silently, and that is losing data, not "
                "approximating.")
        idx.append(j)
        keep.append(inside)
    out[np.ix_(idx[0], idx[1])] = prof[np.ix_(keep[0], keep[1])]
    return out



def _bg_index(sim: td.Simulation, freq0: float, src_center) -> float:
    """Background refractive index at the source plane (needed for the transverse wavenumber
    k_t=k0·n·sinθ at oblique incidence).

    It is the square root of the real part of ε(freq0) at the source center (:func:`_eps_at`);
    the beam and oblique-incidence sources in the validation set all sit in a uniform background
    (BoundaryConditions has a background of n=2, Metasurface/Grating sit in air).
    """
    eps_c = complex(_eps_at(sim, tuple(float(c) for c in src_center), freq0))
    return float(np.sqrt(eps_c.real))


def _eps_of(med, freq0: float) -> complex:
    try:
        return complex(med.eps_model(freq0))
    except Exception:
        return complex(getattr(med, "permittivity", 1.0))


def _medium_at(sim: td.Simulation, point: tuple):
    """The medium at ``point``: a later structure overrides an earlier one, and if none of them
    contains the point, sim.medium is used. (SourceNormalization and Fresnel-style examples put
    the source inside an n=3.5 slab while sim.medium is air; computing k_t and the impedance
    from sim.medium then makes every oblique-incidence reflection wrong, measured at R 0.43
    against the analytic 0.60 for s polarization at θ=15°.)"""
    x, y, z = (np.array([point[0]]), np.array([point[1]]), np.array([point[2]]))
    for st in reversed(list(sim.scene.sorted_structures)):
        try:
            if bool(np.asarray(st.geometry.inside(x, y, z)).ravel()[0]):
                return st.medium
        except Exception:
            continue
    return sim.medium


def _eps_at(sim: td.Simulation, point: tuple, freq0: float) -> complex:
    """ε(freq0) at ``point``, that of :func:`_medium_at`."""
    return _eps_of(_medium_at(sim, point), freq0)


#: The four tangential components used for injection,
#: ``(key, td component name prefix, (kind on the t1 axis, kind on the t2 axis))``.
#: E_c sits at the cell center along its own axis and on the grid lines along the others; H is
#: the other way round. The keys are called Ey/Ez/Hy/Hz following the habit for an x normal,
#: but they really mean E_t1/E_t2/H_t1/H_t2 (cyclic order, which for an x normal coincides).
_TANGENTIAL_COMPS = (("Ey", "E", ("center", "edge")),
                     ("Ez", "E", ("edge", "center")),
                     ("Hy", "H", ("edge", "center")),
                     ("Hz", "H", ("center", "edge")))


class _Plane(NamedTuple):
    """Orientation of the injection plane: the normal ``ax``, the tangential cyclic order
    ``(t1, t2) = ((ax+1)%3, (ax+2)%3)``, the primal edge index ``ks`` the plane sits on, and the
    propagation ``direction`` (±1).

    A dozen functions along the beam carrier path and the ModeSource path all take this same
    group; spelling it out would add four positional parameters to every signature.
    """

    ax: int
    t1: int
    t2: int
    ks: int
    direction: int

    @classmethod
    def of(cls, ax: int, ks: int, direction: int) -> "_Plane":
        t1, t2 = cyclic_axes(ax)
        return cls(ax, t1, t2, ks, direction)


class _Beam(NamedTuple):
    """An analytic beam: ``fields(x, y, z)`` gives its six components on the points of three
    coordinate vectors in um, ``{"Ex": ..., ...}``; ``n_bg`` is the refractive index of the
    background it is evaluated in."""

    fields: object
    n_bg: float


class _SolveCtx(NamedTuple):
    """Everything needed to solve modes on one plane; the main path and the broadband correction
    loop read the same one.

    ``comps`` holds the four tangential components as ``(key, td component name, kinds)``
    (:func:`_tangential_comps`), ``dl_h`` is the spacing from the source plane to the upstream H
    plane in meters, and ``half_sign`` is the sign of the half-cell phase
    (:func:`_half_cell_sign`).
    """

    sim: object
    plane: object
    src: object
    grid: object
    comps: tuple
    dl_h: float
    half_sign: float
    cut: object = None          # the cross-section for OpenEM's own mode solver, for our own objects
    slow: dict = {}             # by which each component moves on less in a bend (_along_a_bend)


def _along_a_bend(grid, src, ax: int, comps) -> dict:
    """For each component, how far a mode moves on along the guide per length along the normal of its
    plane: 1 in a straight guide, and ``1 / (1 + (x - x0) / R)`` in a bend, whose phase fronts turn
    about its centre. ``x0`` is the middle of the plane, where the radius is ``bend_radius``. The wave
    of a guide at an angle advances by the cosine of it."""
    radius = src.mode_spec.bend_radius
    if radius is None:
        return {name: np.cos(float(src.mode_spec.angle_theta)) for name, _, _ in comps}
    trans = transverse_axes(ax)
    radial = trans[1 - int(src.mode_spec.bend_axis)]
    p = cyclic_axes(ax).index(radial)
    axis = grid.axes[radial]
    out = {}
    for name, _, kinds in comps:
        x = axis.centers if kinds[p] == "center" else axis.edges[:-1]
        # outside the plane of the source, where nothing is injected, the factor just stays finite
        part = np.maximum(1.0 + (np.asarray(x) / UM - float(src.center[radial])) / float(radius), 0.05)
        out[name] = (1.0 / part).reshape((-1, 1) if p == 0 else (1, -1))
    return out


def _tangential_comps(t1: int, t2: int) -> tuple:
    """:data:`_TANGENTIAL_COMPS` with the concrete tangential axis names filled in:
    ``(key, td component name, kinds)``."""
    return tuple((nm, eh + "xyz"[t1 if nm[1] == "y" else t2], kind)
                 for nm, eh, kind in _TANGENTIAL_COMPS)


def _beam_profiles(beam: _Beam, grid, pl: _Plane) -> tuple[dict, tuple]:
    """Evaluate the four tangential components analytically on **our own Yee coordinates**, with
    no interpolation. The E profiles are taken on
    the source plane and the H profiles on the neighboring H plane. Returns ``(prof, comps)``,
    where ``comps`` is the component table carrying the plane coordinates."""
    ax, t1, t2, ks, direction = pl
    e_plane = float(grid.axes[ax].edges[ks])
    kh = upstream_h_index(ks, direction)
    h_plane = float(grid.axes[ax].centers[kh])

    def _coords(kind: str, a: int):
        axo = grid.axes[a]
        return (axo.edges[:-1] if kind == "edge" else axo.centers) / UM

    def _prof(td_name: str, kind: tuple, plane_m: float):
        co = [None, None, None]
        co[ax] = [plane_m / UM]
        co[t1] = _coords(kind[0], t1)
        co[t2] = _coords(kind[1], t2)
        arrs = {c: co["xyz".index(c)] for c in "xyz"}
        out = beam.fields(arrs["x"], arrs["y"], arrs["z"])
        a3 = np.asarray(out[td_name]).reshape(
            len(arrs["x"]), len(arrs["y"]), len(arrs["z"]))
        return np.ascontiguousarray(
            np.transpose(a3, (t1, t2, ax))[:, :, 0].astype(np.complex128))

    comps = tuple((nm, td_nm, kind, e_plane if nm[0] == "E" else h_plane)
                  for nm, td_nm, kind in _tangential_comps(t1, t2))
    prof = {nm: _prof(td_nm, kind, pl) for nm, td_nm, kind, pl in comps}
    return prof, comps


def _aperture_weights(grid, bounds, a: int, kind: str) -> np.ndarray:
    """Aperture weight of each sample point along one tangential axis: the **overlap fraction**
    between the cell that sample point belongs to and the source box (``bounds``).

    A cell entirely inside the box gives 1, entirely outside gives 0, and a cell straddling the
    box edge gives its covered fraction (the source box boundary usually falls exactly on a grid
    line, so an edge sample point at the boundary gets ½; the aperture is then symmetric at both
    ends and the discrete injected power matches the analytic aperture power, which uses the
    trapezoidal convention of ``monitor_flux_colocated``).
    """
    _lo_s, _hi_s = bounds
    axo = grid.axes[a]
    if axo.is_flat:                       # 2D flat axis: that one cell always counts in full
        return np.ones(axo.n, dtype=np.float64)
    eg = np.asarray(axo.edges, dtype=np.float64) / UM
    if kind == "center":                  # sample at cell center, own cell = [edges[i], edges[i+1]]
        c_lo, c_hi = eg[:-1], eg[1:]
    else:                                 # sample on grid line edges[i], own cell = between centers
        cen = (eg[:-1] + eg[1:]) / 2.0
        c_lo = np.concatenate([eg[:1], cen[:-1]])
        c_hi = cen
    ov = np.minimum(c_hi, float(_hi_s[a])) - np.maximum(c_lo, float(_lo_s[a]))
    return np.clip(ov / (c_hi - c_lo), 0.0, 1.0)


def _apply_aperture(prof: dict, comps: tuple, grid, src, pl: _Plane) -> dict:
    """Source aperture truncation (2026-09-07).

    A td.PlaneWave / GaussianBeam with a finite aperture only injects current **inside its own
    box**, while the analytic beam profile fills the whole source plane; not truncating amounts
    to firing the plane wave across the entire cross section. EffectiveIndexApproximation's
    size=(0, inf, 0.2) only covers the 0.2 µm thick waveguide core (out of 2.76 µm along the
    whole z axis): without truncation the actual injected power is about 12 times the aperture
    power used for normalization, and the part that lands in the substrate/cladding runs
    straight downstream, flattening the T spectrum (measured T≈10.7, barely varying with
    frequency, against 0.25 to 0.80 from Tidy3D's solver).
    The aperture weights each sample point by the **overlap fraction** between its own cell and
    the source box (see :func:`_aperture_weights`); on a 2D flat axis that one cell always counts
    in full.
    All three conventions were tried (hard cut at 19 cells / hard cut at 20 sample points /
    overlap fraction): the L2 error in T is 1.7% / 3.4% / 1.2% respectively, and 24% in R for
    all three, so the overlap-fraction version was kept.
    """
    bounds = src.bounds
    t1, t2 = pl.t1, pl.t2

    def _box_w(a: int, kind: str) -> np.ndarray:
        return _aperture_weights(grid, bounds, a, kind)

    if not all(_box_w(a, k).min() >= 1.0 for a in (t1, t2) for k in ("edge", "center")):
        for nm, _td_nm, kind, _pl in comps:
            w = np.outer(_box_w(t1, kind[0]), _box_w(t2, kind[1]))
            prof[nm] = prof[nm] * w[:prof[nm].shape[0], :prof[nm].shape[1]]
        print(f"[openem] beam source aperture truncated to its own box (overlap-fraction "
              f"weighting): {'xyz'[t1]} {_box_w(t1, 'edge').sum():.1f}/{grid.axes[t1].n} cells, "
              f"{'xyz'[t2]} {_box_w(t2, 'edge').sum():.1f}/{grid.axes[t2].n} cells")
    return prof


def _colocated_power(prof: dict, grid, src, pl: _Plane) -> float | None:
    """Power over the plane under the colocated convention (2026-09-06): the same integration
    rule as FluxMonitor and tidy3d's |amp|². Returns None when the colocated geometry refuses,
    in which case the caller falls back to the Yee in-place integral.

    The two tangential axes of prof are in cyclic order (t1, t2) while the colocated geometry
    wants them ascending (u, v); for ax=1 those are the other way round, hence the transpose.
    Units: prof is evaluated on µm coordinates while the dS of the colocated integral is in m²,
    so it has to be converted back to µm² below (the units do not cancel out in the 1/√P
    normalization).
    """
    from openem import flux as _flux
    ax, t1, t2, ks = pl.ax, pl.t1, pl.t2, pl.ks
    u, v = sorted((t1, t2))
    if (t1, t2) != (u, v):
        eu, ev, hu, hv = (np.ascontiguousarray(a.T)
                          for a in (prof["Ez"], prof["Ey"], prof["Hz"], prof["Hy"]))
    else:
        eu, ev, hu, hv = prof["Ey"], prof["Ez"], prof["Hy"], prof["Hz"]
    nu, nv = grid.axes[u].n, grid.axes[v].n
    plane = np.stack([eu[:nu, :nv], ev[:nu, :nv], hu[:nu, :nv], hv[:nu, :nv]])[:, None]
    lo_b, hi_b = src.bounds

    class _Spec:
        # Duck-typed stand-in for a FluxMonitor to feed monitor_flux_colocated: it only reads
        # these fields (name/axis/plane_index/frac/normal_dir/t_bounds), while
        # model.FluxMonitor has no frac and demands freqs/source_spectrum, so it is not
        # constructed directly.
        name, axis, plane_index, frac, normal_dir = src.name or "beam", ax, int(ks), 0.0, +1
        t_bounds = ((float(lo_b[u]) * UM, float(hi_b[u]) * UM),
                    (float(lo_b[v]) * UM, float(hi_b[v]) * UM))
    try:
        # monitor_flux_colocated's area elements are in meters (grid.edges), while the
        # downstream scale=1/√p_inj is calibrated in µm² (the old algorithm's dA=axis_dl/UM is
        # in µm²), so this has to be divided by UM². Missing that on 2026-09-07 blew the fields
        # up by 1e6 (EdgeCoupler/EffectiveIndexApproximation reported divergence,
        # BilayerSiNSiGC was silently wrong).
        return abs(float(_flux.monitor_flux_colocated(plane.astype(np.complex128), grid, _Spec())[0])) / (UM ** 2)
    except (ValueError, NotImplementedError) as _e:
        # The source fills a periodic/Bloch axis (an oblique-incidence plane wave): the
        # colocated geometry refuses to drop the edge samples. A plane wave is smooth in the
        # transverse direction and the Yee in-place convention is accurate as it is, so fall
        # back to the original algorithm (the Fresnel criterion in test_oblique relies on it).
        print(f"[openem] the colocated convention is unusable for beam normalization "
              f"({str(_e)[:60]}...), falling back to the Yee in-place integral")
        return None


def _yee_power(prof: dict, grid, pl: _Plane) -> float:
    """Power over the plane from the Yee in-place integral, ½Re∫(E_t1·H_t2* - E_t2·H_t1*)dA (E
    and H are half a cell apart, which is negligible for a smooth profile).
    The area elements follow the same rule as the flux (flux.axis_dl: a true 2D flat axis uses
    FLAT_AXIS_M, everything else the actual dl); otherwise a single-cell transverse axis
    (GratingEfficiency at y=0.01 µm) would normalize the source by 0.01 while the flux counts
    1 µm, a factor of 100."""
    from openem import flux as _flux
    dl1 = np.asarray(_flux.axis_dl(grid.axes[pl.t1])[0], dtype=np.float64) / UM   # µm
    dl2 = np.asarray(_flux.axis_dl(grid.axes[pl.t2])[0], dtype=np.float64) / UM
    dA = np.outer(dl1[:prof["Ey"].shape[0]], dl2[:prof["Ey"].shape[1]])

    def _sz(a):
        return a[:dA.shape[0], :dA.shape[1]]
    p_inj = 0.5 * float(np.real(np.sum((_sz(prof["Ey"]) * np.conj(_sz(prof["Hz"]))
                                        - _sz(prof["Ez"]) * np.conj(_sz(prof["Hy"]))) * dA)))
    return abs(p_inj)


def _injected_power(prof: dict, grid, src, pl: _Plane) -> float:
    """Power over the plane: if the colocated convention produced nothing (it is switched off,
    or the geometry refused), fall back to the Yee in-place integral."""
    from openem import flux as _flux
    p_inj = (_colocated_power(prof, grid, src, pl)
             if _flux.flux_quadrature() == "colocated" else None)
    if p_inj is None:
        p_inj = _yee_power(prof, grid, pl)
    return p_inj


def _beam_carrier(sim, src, grid, beam: _Beam, pl: _Plane) -> ModeSource:
    """Any tidy3d beam profile (GaussianBeam / PlaneWave) -> a ModeSource carrier.

    Each component is evaluated analytically on **our own Yee coordinates**
    (:func:`_beam_profiles`), with no interpolation. The tangential pair is in cyclic order
    t1/t2, the E profiles are taken on the source plane and the H profiles on the neighboring H
    plane (when the phase front is curved or tilted, evaluating analytically is more accurate
    than the half-cell approximation, so ph=1). At oblique incidence the transverse phase
    e^{i k_t·r_t} is already built into the profile, so it agrees naturally with the wave vector
    of the Bloch boundary (the same k_t).
    """
    from openem.model import ModeSource as _MS
    ax, ks, direction = pl.ax, pl.ks, pl.direction
    prof, comps = _beam_profiles(beam, grid, pl)
    prof = _apply_aperture(prof, comps, grid, src, pl)         # source aperture truncation
    # ---- The same convention as ModeSource (2026-09-04, calibrated on an oblique-incidence
    # probe) ----
    # 1) Normalize the profile to **unit power**: a mode profile is unit power to begin with,
    #    and both the downstream injection coefficient and normalize.field_norm (the mode branch
    #    only divides by D) are calibrated on that convention. A beam profile comes at unit
    #    **amplitude** (|E|=1 for a plane wave), so using it directly loses a factor
    #    2η₀/(n·A): a 5° plane wave measured a transmission of 1.9e-3 against 1.0 from Tidy3D's
    #    solver. The power is computed numerically over the plane as
    #    ½Re∫(E_t1·H_t2* - E_t2·H_t1*)dA (see _injected_power). For a plane wave this lands
    #    back exactly on Tidy3D's |E| = √(2η₀/(n·A_µm²)) convention.
    # 2) Time table ×2: the ½ convention of mode injection (the amp_e table is twice the source
    #    time series, and normalize.source_table divides by 2 again). The carrier used not to
    #    multiply by 2, which left the field twice and the power four times too large.
    p_inj = _injected_power(prof, grid, src, pl)
    if p_inj > 0:
        scale = 1.0 / np.sqrt(p_inj)          # not prof / sqrt(p_inj): the rounding differs
        prof = {k: v * scale for k, v in prof.items()}
        print(f"[openem] beam carrier profile normalized to unit power: plane power "
              f"{p_inj:.3e} → ×{scale:.3f}")
    n = np.arange(sim.num_time_steps + 1, dtype=np.float64)
    dt = float(sim.dt)
    # The ×2 applies only at **normal incidence** (the real path, where the injection kernel
    # takes Re under the ½ convention). Oblique incidence goes down the complex Bloch path,
    # where the injection kernel consumes the full complex amplitude and must not be multiplied
    # by 2 again: measured on an oblique probe, a 5° plane wave transmitted 4.0 with the ×2
    # (against 1.0 from Tidy3D's solver) and exactly 1.0 without it; a GaussianBeam at 0° gave
    # 0.612 with the ×2 against Tidy3D's 0.613.
    # The test is **whether the solver takes the complex Bloch path** (the same as
    # model.any_bloch), not angle_theta>0: an oblique beam in an all-PML domain (the k-space
    # projection example in FieldProjections) takes the real path, and treating it as oblique
    # incidence would halve the field and quarter the power (measured: upstream flux 0.250 for a
    # Gaussian beam at θ=30°).
    from openem.scene import boundaries as _bnd
    _cplx = any(k != 0.0 for k in _bnd.bloch_vector(sim))
    _fac = 1.0 if _cplx else 2.0
    if _cplx:
        # The complex Bloch path injects the full complex amplitude (the analytic signal), whose
        # +f spectrum is twice that of Re(·) on the real path, while the normalization divisor
        # (source_table takes amp_e/2) still follows the real-path convention, leaving the field
        # twice and the power four times too large (measured on an oblique probe: 4.000 for a 5°
        # plane wave; 2.514/0.630 = 3.99, i.e. exactly 4, for a 10° Gaussian beam).
        # A further ×½ on the profile cancels it. (This and the ×scale above are two separate
        # multiplications and must not be merged into v*(scale*0.5): the rounding differs.)
        prof = {k: v * 0.5 for k, v in prof.items()}
    amp_e = _fac * np.asarray(src.source_time.amp_time(n * dt), dtype=np.complex128)
    amp_h = _fac * np.asarray(src.source_time.amp_time((n + 0.5) * dt), dtype=np.complex128)
    if direction < 0:
        # The profile is the backward beam evaluated analytically at src.direction="-" (its
        # tangential H is already flipped relative to the forward beam), while the injection
        # kernel follows the ModeSource convention and takes the **forward** profile, flipping H
        # itself through sources_setup._MODE_SIGNS[-1]. Flipping twice means injecting -(the
        # forward beam), which still travels forward (measured: GaussianBeam "-" gave an
        # upstream flux of +1.045 and a downstream one of -0.045). So flip H back to the forward
        # convention; the analytic phase on the E plane and on the upstream half-cell H plane is
        # left alone.
        prof["Hy"] = -prof["Hy"]
        prof["Hz"] = -prof["Hz"]
    return _MS(plane_index=ks, direction=direction, axis=ax,
               ey_inc=prof["Ey"], ez_inc=prof["Ez"],
               hy_inc=prof["Hy"], hz_inc=prof["Hz"],
               amp_e=np.ascontiguousarray(amp_e),
               amp_h=np.ascontiguousarray(amp_h),
               n_eff=complex(beam.n_bg))


def beam_source(sim: td.Simulation, src, grid, pol_angle=None) -> ModeSource:
    """``GaussianBeam``, ``AstigmaticGaussianBeam``, ``ThinLensBeam`` or an oblique ``PlaneWave`` ->
    a :class:`openem.model.ModeSource` with the profile of :mod:`openem.scene.beams`.

    Normal incidence uses the real solver; oblique incidence (angle_theta>0) triggers the
    complex path through the scene's Bloch boundaries (:func:`_beam_carrier`). ``pol_angle`` stands
    in for the polarization angle of the source when given."""
    ax = normal_axis(src.size)
    direction = sign_of(src.direction)
    ks = source_plane(grid, ax, src)
    f0 = waveform.central_frequency(src.source_time)
    n_bg = _bg_index(sim, f0, src.center)
    return _beam_carrier(sim, src, grid, _Beam(beams.on_points(src, n_bg, f0, pol_angle), n_bg),
                         _Plane.of(ax, ks, direction))


def plane_wave_beam(sim: td.Simulation, src, grid) -> ModeSource:
    """A ``td.PlaneWave`` that the auxiliary grid does not take -> a ModeSource carrier.

    A normal-incidence plane wave along z goes through :func:`scene.sources.plane_wave` (the 1D
    auxiliary grid, which is cheaper); this takes oblique incidence (angle_theta>0), whose
    profile carries a transverse phase and therefore has to take the complex Bloch path, and
    normal incidence along the other axes, or from a part of the plane (:func:`_along_its_axis`).
    """
    from openem.scene import boundaries as _bnd

    base = beam_source(sim, src, grid)
    if abs(np.sin(float(src.angle_theta))) < 1e-12 and not any(k != 0.0 for k in _bnd.bloch_vector(sim)):
        return _along_its_axis(sim, src, grid, base)
    band = _plane_wave_band(sim)
    if band is None and not (int(src.num_freqs or 1) > 1 and abs(np.sin(float(src.angle_theta))) > 1e-12
                             and any(k != 0.0 for k in _bnd.bloch_vector(sim))):
        return base
    return _over_band(sim, src, grid, base, band)


def _along_its_axis(sim: td.Simulation, src, grid, base: ModeSource) -> ModeSource:
    """``base``, the carrier of a plane wave across its plane with the profile of ``freq0``, made the
    plane wave of every frequency of its pulse.

    What the profile of ``freq0`` has as a phase is a time: the wave is at the plane of E, and at that
    of H beside it, by the distance to the centre of the source over ``c / n`` later. So the profiles
    become real and the pulse is taken at those times. In a medium that changes with the frequency
    every frequency has its own ``n`` between the two planes, for the time and for the ratio of H to E;
    that it carries one watt at each of them is left to :func:`openem.normalize.field_norm`.
    """
    import dataclasses
    f0, index = waveform.central_frequency(src.source_time), complex(base.n_eff).real
    direction, axis = base.direction, grid.axes[base.axis]
    centre = tuple(float(c) for c in src.center)
    medium = _medium_at(sim, centre)
    low, high = src.source_time.frequency_range(num_fwidth=4.0)
    eps = [_eps_of(medium, float(f)) for f in (f0, max(low, 0.01 * f0), high)]
    plain = all(abs(e - eps[0]) <= 1e-9 * abs(eps[0]) and abs(e.imag) <= 1e-9 * abs(e) for e in eps)
    dt = float(sim.dt)
    whole = np.arange(sim.num_time_steps + 1, dtype=np.float64) * dt

    def pulse(times) -> np.ndarray:
        return 2.0 * np.asarray(src.source_time.amp_time(times), dtype=np.complex128)

    def of_h(on, upstream) -> np.ndarray:
        """The pulse that H has at its plane, ``on`` metres along the wave and ``upstream`` of that of E,
        for the profile that has H for ``index``."""
        if plain:
            return pulse(whole + 0.5 * dt - index * on / C_0)

        def gain(f):
            n = np.sqrt(np.asarray(medium.eps_model(f), dtype=np.complex128))
            return n / index * np.exp(-2j * np.pi * f * n * upstream / C_0)
        return waveform.filtered(pulse(whole + 0.5 * dt - index * (on + upstream) / C_0), dt, gain)

    way = [direction * (float(at) - centre[base.axis] * UM) for at in
           (axis.edges[base.plane_index], axis.centers[upstream_h_index(base.plane_index, direction)])]
    back = [np.exp(-2j * np.pi * f0 * index * on / C_0) for on in way]
    return dataclasses.replace(
        base, pulse=np.ascontiguousarray(pulse(whole)), freq0=float(f0),
        ey_inc=(base.ey_inc * back[0]).real + 0j, ez_inc=(base.ez_inc * back[0]).real + 0j,
        hy_inc=(base.hy_inc * back[1]).real + 0j, hz_inc=(base.hz_inc * back[1]).real + 0j,
        amp_e=np.ascontiguousarray(pulse(whole - index * way[0] / C_0)),
        amp_h=np.ascontiguousarray(of_h(way[1], way[0] - way[1])))


def delay(sim: td.Simulation, src) -> tuple[float, float, float]:
    """``n sin(theta)`` times the direction of a plane wave along its source plane, per axis: how
    much later it arrives further along the surface, times ``c``."""
    ax = normal_axis(src.size)
    index = _bg_index(sim, float(src.source_time.freq0), src.center)
    return tuple(0.0 if a == ax else float(index * v) for a, v in enumerate(waves.travel(src)))


def fixed_angle_wave(sim: td.Simulation, src, grid) -> tuple[ModeSource, Tilt]:
    """A plane wave whose angle is the same at every frequency (``FixedAngleSpec``), and the time
    in which it enters straight (:mod:`openem.tilted`).

    In that time the wave is uniform over its plane, so the profiles are constants: the wave
    of unit power through the plane, as for every profile. What changes from the plane of E to the
    plane of H beside it is only the delay ``n cos(theta) / c`` times their distance, which the two
    tables of samples hold, counted from the centre of the source.
    """
    from openem import flux as _flux
    from openem.cpml import ETA_0
    from openem.model import ModeSource, Tilt
    ax, direction = normal_axis(src.size), sign_of(src.direction)
    ks = source_plane(grid, ax, src)
    centre = tuple(float(c) for c in src.center)
    f0 = float(src.source_time.freq0)
    band = [f0, *(float(f) for f in src.source_time.frequency_range())]
    eps = [complex(_eps_at(sim, centre, f)) for f in band]
    if any(abs(e - eps[0]) > 1e-9 * abs(eps[0]) or abs(e.imag) > 1e-9 * abs(e) for e in eps):
        raise NotImplementedError(
            "a plane wave with a fixed angle: the medium at the source has to be lossless and the "
            f"same at all frequencies, but its permittivity is {eps[0]:.6g} at the centre and "
            f"{eps[1]:.6g}, {eps[2]:.6g} at the ends of the band")
    index = float(np.sqrt(eps[0].real))
    way, along = waves.travel(src), delay(sim, src)
    e = waves.polarization(src)
    h = np.cross(way, e) * index / ETA_0
    t1, t2 = cyclic_axes(ax)
    n1, n2 = grid.axes[t1].n, grid.axes[t2].n
    area = float(np.prod([np.sum(_flux.axis_dl(grid.axes[t])[0]) for t in (t1, t2)])) / UM ** 2
    size = 1.0 / np.sqrt(0.5 * abs(e[t1] * h[t2] - e[t2] * h[t1]) * area)
    # the injection takes the H of the wave towards the positive side, as in _beam_carrier
    e1, e2, h1, h2 = (np.full((n1, n2), size * v, dtype=np.complex128) for v in
                      (e[t1], e[t2], direction * h[t1], direction * h[t2]))

    dt = float(sim.dt)
    times = 0.5 * dt * np.arange(2 * sim.num_time_steps + 1, dtype=np.float64)

    def samples(at: float) -> np.ndarray:
        """Twice the pulse, which is what a real field takes of it, on the plane at ``at`` (m)."""
        late = index * way[ax] * (at - centre[ax] * UM) / C_0
        return 2.0 * np.asarray(src.source_time.amp_time(times - late), dtype=np.complex128)

    axis = grid.axes[ax]
    amp_e = samples(float(axis.edges[ks]))
    amp_h = samples(float(axis.centers[upstream_h_index(ks, direction)]))
    whole = 2.0 * np.asarray(src.source_time.amp_time(times[::2]), dtype=np.complex128)
    source = ModeSource(plane_index=ks, direction=direction, axis=ax, ey_inc=e1, ez_inc=e2,
                        hy_inc=h1, hz_inc=h2, amp_e=whole, amp_h=amp_h[1::2],
                        n_eff=complex(index))
    tilt = Tilt(axis=ax, shift=along,
                origin=tuple(c * UM for c in centre), amp_e=amp_e.real, amp_h=amp_h.real)
    return source, tilt


def _plane_wave_band(sim: td.Simulation):
    """The band ``(lowest, highest)`` in Hz over which the simulation asks its plane waves at an
    angle to hold (:data:`openem.oblique.BAND` of ``sim.attrs["openem"]``), or None."""
    from openem.oblique import BAND
    from openem.ports import ATTRS_KEY
    value = ((getattr(sim, "attrs", None) or {}).get(ATTRS_KEY) or {}).get(BAND)
    if value is None:
        return None
    try:
        lo, hi = (float(v) for v in value)
    except (TypeError, ValueError):
        lo = hi = float("nan")
    if not 0.0 < lo <= hi:
        raise ValueError(f"{ATTRS_KEY}.{BAND} must be (lowest, highest) in Hz, got {value!r}")
    return lo, hi


def _over_band(sim: td.Simulation, src, grid, base: ModeSource, band) -> ModeSource:
    """``base``, the carrier of a plane wave at an angle with the profile of ``freq0``, made
    the plane wave of every frequency of ``band`` (:mod:`openem.oblique`). Without a band, the wave
    that Tidy3D's ``num_freqs`` asks for: right at every frequency at which the monitors read, by the
    formulas of the continuum, and at ``freq0`` as it was.

    The wave is split into its s and its p part, whose impedances change differently with
    frequency. Each part is the profile of that polarization, injected once more with the
    filtered pulses of :func:`openem.oblique.corrections`; these go into the broadband terms of
    the carrier, which the solvers add to the injection of the profile itself. The profile and
    its pulse stay as they are, and so does everything that reads them (normalize.py).

    The filtered pulses also turn the wave of the formulas into the wave of the grid, at
    ``freq0`` too (with a band). That is exact for s and p in a grid that is uniform along the
    boundaries; a wave whose plane of incidence lies across both of them keeps the directions of s
    and p of the continuum, a difference of the order of the grid dispersion.
    """
    import dataclasses

    from openem import oblique
    from openem.scene import boundaries as _bnd

    if not any(k != 0.0 for k in _bnd.bloch_vector(sim)):
        raise NotImplementedError(
            "a plane wave at an angle over a band needs periodic boundaries with the phase "
            "shift of the wave (td.Boundary.bloch); this simulation has none")
    ax = normal_axis(src.size)
    direction = sign_of(src.direction)
    ks = source_plane(grid, ax, src)
    f0 = waveform.central_frequency(src.source_time)
    centre = tuple(float(c) for c in src.center)
    ends = band or src.source_time.frequency_range(num_fwidth=1.5)
    eps = [complex(_eps_at(sim, centre, float(f))) for f in (f0, *ends)]
    if any(abs(e - eps[0]) > 1e-9 * abs(eps[0]) or abs(e.imag) > 1e-9 * abs(e) for e in eps):
        if band is None:
            print("[openem] the medium at the source of a plane wave at an angle absorbs or changes with "
                  "the frequency: the profile of freq0 is used for its whole band")
            return base
        raise NotImplementedError(
            "a plane wave at an angle over a band: the material at the source plane has to be "
            f"lossless and the same at all frequencies, but its permittivity is {eps[0]:.6g} at "
            f"the centre and {eps[1]:.6g}, {eps[2]:.6g} at the two ends of the band")
    index = float(np.sqrt(eps[0].real))
    axis = grid.axes[ax]
    plane_e = float(axis.edges[ks])
    dz_h = abs(plane_e - float(axis.centers[upstream_h_index(ks, direction)]))
    dz_e = direction * (plane_e - centre[ax] * UM)
    n = np.arange(sim.num_time_steps + 1, dtype=np.float64)
    dt = float(sim.dt)
    whole = np.asarray(src.source_time.amp_time(n * dt), dtype=np.complex128)
    half = np.asarray(src.source_time.amp_time((n + 0.5) * dt), dtype=np.complex128)
    # the two components along the boundaries of the direction of travel, and the cell sizes
    # there: where the cells of an axis are all the same, the wave of the grid is known exactly
    tangential = cyclic_axes(ax)
    sines = [float(waves.travel(src)[t]) for t in tangential]
    cells = []
    for t in tangential:
        dl = np.asarray(grid.axes[t].dl, dtype=np.float64)
        cells.append(float(dl.mean()) if np.ptp(dl) <= 1e-9 * dl.max() else None)
    pol = float(src.pol_angle)
    terms = []
    # Tidy3D counts the polarization angle from the plane of incidence: 0 is p, 90 degrees is s
    for name, weight, at in (("p", np.cos(pol), 0.0), ("s", np.sin(pol), 0.5 * np.pi)):
        if abs(weight) < 1e-9:
            continue
        part = beam_source(sim, src, grid, pol_angle=at)
        a_e, a_h = (oblique.corrections(whole, half, dt, band, f0, sines, index, name, dz_h, dz_e, cells)
                    if band else oblique.of_all(whole, half, dt, f0, sines, index, name, dz_h, dz_e))
        terms.append((weight, part, a_e, a_h))

    def stack(pick):
        return np.ascontiguousarray(np.stack([pick(term) for term in terms]))

    return dataclasses.replace(
        base,
        bb_ey=stack(lambda t: t[0] * t[1].ey_inc), bb_ez=stack(lambda t: t[0] * t[1].ez_inc),
        bb_hy=stack(lambda t: t[0] * t[1].hy_inc), bb_hz=stack(lambda t: t[0] * t[1].hz_inc),
        bb_amp_e=stack(lambda t: t[2]), bb_amp_h=stack(lambda t: t[3]), bb_complex=True)

#: Frequency points whose source spectrum falls below this fraction of the peak stay out of the
#: polynomial interpolation: Lₖ is a polynomial of degree K-1 and outside the band it amplifies
#: numerical noise until it diverges.
_BB_SPEC_FLOOR = 1e-8


def _lagrange_basis(nodes: np.ndarray, f: np.ndarray) -> np.ndarray:
    """The Lagrange basis on the nodes; returns shape ``(len(nodes), len(f))``."""
    nodes = np.asarray(nodes, dtype=np.float64)
    f = np.atleast_1d(np.asarray(f, dtype=np.float64))
    out = np.ones((nodes.size, f.size), dtype=np.float64)
    for k in range(nodes.size):
        for j in range(nodes.size):
            if j != k:
                out[k] *= (f - nodes[j]) / (nodes[k] - nodes[j])
    return out


def _bb_amps(source_time, nodes, num_steps: int, dt: float):
    """Time-domain coefficients of the broadband expansion, ``aₖ(t) = IFFT[Lₖ(f)·S(f)]``.

    Returns a whole-step set and a half-step set, both of shape ``(K, num_steps+1)``. The
    half-step set comes from sampling ``amp_time((n+0.5)dt)`` directly and then filtering: the
    two sequences have the same length and the same dt, so they share one frequency grid and the
    half-cell offset is already in the samples.

    The transform is twice as long as the run: it is periodic, and what the filter puts before the
    start would otherwise come in at the end of the run, at up to half the strength of the pulse.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    n = np.arange(num_steps + 1, dtype=np.float64)
    room = 2 * n.size
    out = []
    for off in (0.0, 0.5):
        s = np.asarray(source_time.amp_time((n + off) * dt), dtype=np.complex128)
        spec = np.fft.fft(s, room)
        fr = np.fft.fftfreq(room, dt)
        # Both gates are needed: (1) frequency points whose spectrum is too weak stay out (both
        # the division and the interpolation are meaningless there); (2) **the range has to be
        # limited to the node interval**: the profiles were only solved on [f_min, f_max], there
        # is nothing to go on outside it, and the degree K-1 Lₖ grows exponentially there
        # (measured injected power of 2.4e8 when this gate was missing, where it should be ~1).
        # A zero correction term outside the interval means falling back to P₀.
        # Both the test and the evaluation use **|f|**: amp_time returns the analytic signal
        # (exp(-i2πf₀t)·envelope) and numpy's FFT puts its content on the **negative** frequency
        # -f₀. Masking by the positive frequency interval filters the whole content away
        # (measured: aₖ dropped to 2e-8 and Σₖaₖ≈0), while not limiting the interval at all lets
        # Lₖ diverge at -f₀ (measured injected power 2.4e8). The physical frequency of a
        # negative-frequency component is just |f|, so both places take the absolute value.
        # Outside the interval the value is **clamped to the boundary** rather than zeroed:
        # zeroing means falling back to P₀, whereas the profile of the nearest node is clearly
        # closer to the truth than the one at f0; after clamping, Lₖ takes its boundary value,
        # which is bounded and continuous and does not run away the way polynomial extrapolation
        # would.
        af = np.clip(np.abs(fr), nodes.min(), nodes.max())
        keep = np.abs(spec) > _BB_SPEC_FLOOR * np.abs(spec).max()
        lag = np.zeros((len(nodes), room), dtype=np.float64)
        lag[:, keep] = _lagrange_basis(nodes, af[keep])
        out.append(np.stack([np.fft.ifft(lag[k] * spec)[:n.size]
                             for k in range(len(nodes))]))
    return out[0], out[1]


#: Only a mismatch above this value actually builds the broadband correction terms (which costs
#: K extra mode solves); below it, single-profile injection is kept, bitwise identical to what
#: it was before the change.
BB_BUILD_MIN = 1e-3
#: The check looks at no more frequencies than this, spread evenly over those that are read out.
BB_CHECK_MOST = 9


def _check_broadband(sim: td.Simulation, src, plane: td.Box, cut=None) -> float:
    """``num_freqs>1``: measure how badly using only the freq0 profile misses at the edges of
    the band, and raise if it is too large.

    Tidy3D uses ``num_freqs`` frequency points for a Chebyshev interpolation (or a pole fit) to
    approximate **how the profile varies with frequency**; we take only the single profile at
    ``freq0``. The error of that approximation is the normalized overlap deficit
    ``1 - |<E(f)|E(f0)>|``.

    **Measured at the monitor frequencies, not at the band edges**: in a linear system the
    readout at frequency f is determined only by the source content at f, and the two injections
    agree exactly at f0, so the mismatch is an error only at the frequencies actually read out
    (MoS2Waveguide: the single monitor frequency is exactly f0, so the mismatch is 1.5e-01 at
    the band edges but 0 where it is read). With no frequency-carrying monitor, the original
    criterion (the band edges) is kept.

    Measured on the validation set (bandwidths all 9-10%, monitors covering the band):
    GroupDelayCalculation 1.3e-03, StripToSlotConverters 2.5e-03, MMIMeepBenchmark 1.4e-03.
    Since 2026-08-30 **real broadband injection exists** (see the expansion at the end of
    :func:`mode_source`), so this no longer blocks anything; it only measures the mismatch and
    hands it to the caller: above :data:`BB_BUILD_MIN` the correction terms are built, below it
    the single profile is kept (which saves K mode solves and stays bitwise identical to before
    the change). The historical limit of 1e-2, which used to fail closed when exceeded, is noted
    here for the record.

    Returns:
        The largest mismatch over the frequencies looked at (both ends of the band and up to
        :data:`BB_CHECK_MOST` in all), or the first one found above :data:`BB_BUILD_MIN`.
    """
    fg = np.asarray(src.frequency_grid, dtype=np.float64)
    f0 = waveform.central_frequency(src.source_time)
    mi = int(src.mode_index)

    from openem.scene.media import monitor_freqs
    fmons = monitor_freqs(sim)
    eval_freqs = (np.unique(np.concatenate(fmons)) if fmons
                  else np.array([fg.min(), fg.max()]))
    # The profile changes smoothly with the frequency, so the mismatch is largest at an end of the
    # band; one solve for every frequency of a monitor (101 of them, 17 s) only repeats that.
    if eval_freqs.size > BB_CHECK_MOST:
        eval_freqs = eval_freqs[np.linspace(0, eval_freqs.size - 1, BB_CHECK_MOST).round().astype(int)]

    def prof(fr: float) -> np.ndarray:
        # the same plane as mode_source (including the OPENEM_MODESRC_PAD growth); with pad=0
        # it is src's own box
        if cut is not None:
            v = guided.solve(cut, src.mode_spec, fr).E[:2, ..., mi].ravel()
            return v / np.linalg.norm(v)
        from tidy3d.plugins.mode import ModeSolver
        d = cached_solve(ModeSolver(
            simulation=sim, plane=plane,
            mode_spec=src.mode_spec, freqs=[float(fr)], colocate=True))
        v = np.concatenate([np.asarray(getattr(d, n).isel(f=0, mode_index=mi)).ravel()
                            for n in ("Ey", "Ez")])
        return v / np.linalg.norm(v)

    # From the far ends of the band inwards, and no further than it takes to know: the mismatch
    # grows with the distance from f0, so the first solve often settles it.
    p0, worst = prof(f0), 0.0
    for fr in sorted((float(fr) for fr in eval_freqs if fr != f0), key=lambda fr: -abs(fr - f0)):
        worst = max(worst, 1.0 - abs(np.vdot(prof(fr), p0)))
        if worst > BB_BUILD_MIN:
            break
    if worst > BB_BUILD_MIN and not len(np.atleast_1d(src.frequency_grid)) > 1:
        # The expansion is genuinely needed but there are no nodes: without a frequency_grid
        # there is no interpolation basis, so it is better to stop here than to fall back to the
        # single profile silently.
        raise NotImplementedError(
            f"num_freqs={src.num_freqs} has a mismatch of {worst:.2e} and needs broadband "
            f"injection, but src.frequency_grid only holds "
            f"{len(np.atleast_1d(src.frequency_grid))} nodes.")
    return float(worst)


def _mode_profile_at(ctx: _SolveCtx, pl: _Plane,
                     f_inj: float) -> tuple[dict, complex, float, dict]:
    """Solve the mode on ``plane`` at ``f_inj`` and place it into the whole transverse plane:
    ``(prof, n_eff, k_prop, ph)``.

    ``prof`` holds the four tangential components (with neither the snap phase nor the half-cell
    phase applied); ``k_prop`` is the wavenumber that actually advances on the grid; ``ph`` is
    the half-cell phase factor of the H plane, for ``Hy`` and ``Hz``. Shared by the main path and the broadband
    correction loop.

    The incident plane of H sits half a cell **upstream in the propagation direction**: ks-½
    forward, ks+½ backward (the way ``dl_h`` is taken already reflects this). In both directions
    the H plane is half a cell earlier than the E plane, so the phase factor **carries no
    direction**. With direction included, backward directionality drops from 1.08e-07 to
    2.07e-02 (four sets of measurements are recorded in the comments of
    sources_setup._MODE_SIGNS).
    """
    src = ctx.src
    if ctx.cut is not None:
        prof, n_eff = guided.source_profile(ctx.cut, src.mode_spec, int(src.mode_index), f_inj,
                                            src.direction)
        if getattr(src, "closed_rim", False):
            prof = guided.with_closed_rim(ctx.cut, prof)
    else:
        prof, n_eff = _tidy3d_profile(ctx, pl, f_inj)
    beta = 2 * np.pi * f_inj / C_0 * n_eff.real         # 1/m (the β the transverse operator sees)
    dl_h = ctx.dl_h
    k_prop = _k_num(beta, dl_h) if _disc_on() else beta   # wavenumber advancing on the grid
    ph = {name: np.exp(ctx.half_sign * 1j * k_prop * dl_h / 2.0 * ctx.slow[name])
          for name in ("Hy", "Hz")}
    return prof, n_eff, k_prop, ph


def _tidy3d_profile(ctx: _SolveCtx, pl: _Plane, f_inj: float) -> tuple[dict, complex]:
    """``(prof, n_eff)`` of :func:`_mode_profile_at` from Tidy3D's local mode solver."""
    from tidy3d.plugins.mode import ModeSolver

    src, grid = ctx.src, ctx.grid
    t1, t2, ax = pl.t1, pl.t2, pl.ax
    # The backward mode is the forward one with H turned round, which the update does, except in a
    # guide that leaves the plane at an angle: that one is solved for, and its H turned here.
    leans = bool(src.mode_spec.angle_theta) and src.direction == "-"
    md = cached_solve(ModeSolver(
        simulation=ctx.sim, plane=ctx.plane, mode_spec=src.mode_spec, freqs=[f_inj], colocate=False,
        **({"direction": "-"} if leans else {})))
    sel = {"f": 0, "mode_index": int(src.mode_index)}
    n_eff = complex(np.asarray(md.n_eff.isel(**sel)))
    prof = {}
    for nm, td_nm, kind in ctx.comps:
        a = getattr(md, td_nm).isel(**sel)
        co = [np.asarray(a.coords[c], dtype=np.float64) for c in "xyz"]
        # Reshape explicitly by coordinate rather than using squeeze: in a 2D simulation some
        # other axis may also be down to a single point, and squeeze would collapse (n, 1) into
        # one dimension, which no longer matches _place's two-dimensional indexing.
        # First lay it out in 3D as (x, y, z), then transpose to (t1, t2, normal) and take the
        # layer at the source plane.
        a3 = np.asarray(a.data, dtype=np.complex128).reshape(
            co[0].size, co[1].size, co[2].size)
        arr = np.transpose(a3, (t1, t2, ax))[:, :, 0]
        if leans and nm[0] == "H":
            arr = -arr
        prof[nm] = _place(arr, [co[0], co[1], co[2]], grid, kind, tangs=(t1, t2))
    return prof, n_eff


def _broadband_terms(ctx: _SolveCtx, pl: _Plane, dx: float,
                     prof: dict, ph: dict) -> dict:
    """Broadband correction terms. The expansion (an identity, since Σₖ Lₖ ≡ 1):
        P(f) ≈ P₀ + Σₖ Lₖ(f)·(Pₖ - P₀)
    It is written as a base term plus corrections rather than as Σₖ LₖPₖ so that the base term
    is still the f0 profile times the full waveform, which leaves normalize.py's reading of
    amp_e as the source spectrum untouched. Each node adds the source-plane snap phase with its
    own k_prop_k (``dx = x_e - x_c``), and then the half-cell phase for the H components.

    The nodes are those of the source (``frequency_grid``). Beyond the outermost ones the weights
    stay as they are there (see :func:`_bb_amps`), so they have a kink at these two frequencies. A
    kink rings, and what it does before the start of the run is lost: for a profile that changes
    evenly with the frequency, up to 2 % of the correction (not of the wave) is wrong near the
    outermost nodes and .3 % in the middle half of the band, with 3 or 7 nodes alike.
    In two devices the lost part was 1e-3 to 2e-3 and 3e-4 to 9e-4 of the mode amplitudes; a pulse
    that starts later (``offset`` of its source time) loses less.
    """
    sim, src, comps = ctx.sim, ctx.src, ctx.comps
    dt = float(sim.dt)
    nodes = np.asarray(src.frequency_grid, dtype=np.float64)
    stacks: dict = {nm: [] for nm, _, _ in comps}
    for fk in nodes:
        fk_inj = _freq_eff(float(fk), dt) if _disc_on() else float(fk)
        pk_all, _n_eff_k, k_prop_k, ph_k = _mode_profile_at(ctx, pl, fk_inj)
        for nm, _td_nm, _kind in comps:
            # snap phase, node k_prop
            pk = pk_all[nm] * np.exp(1j * pl.direction * k_prop_k * dx * ctx.slow[nm])
            stacks[nm].append(pk * ph_k.get(nm, 1.0))
    ae_k, ah_k = _bb_amps(src.source_time, nodes, sim.num_time_steps, dt)
    base = {"Ey": prof["Ey"], "Ez": prof["Ez"],
            "Hy": prof["Hy"] * ph["Hy"], "Hz": prof["Hz"] * ph["Hz"]}
    return {
        "bb_ey": np.ascontiguousarray(np.stack(stacks["Ey"]) - base["Ey"]),
        "bb_ez": np.ascontiguousarray(np.stack(stacks["Ez"]) - base["Ez"]),
        "bb_hy": np.ascontiguousarray(np.stack(stacks["Hy"]) - base["Hy"]),
        "bb_hz": np.ascontiguousarray(np.stack(stacks["Hz"]) - base["Hz"]),
        "bb_amp_e": np.ascontiguousarray(ae_k),
        "bb_amp_h": np.ascontiguousarray(ah_k),
    }


def by_our_solver(sim, spec) -> bool:
    """Whether OpenEM's own mode solver (:mod:`openem.scene.guided`) works out the modes: for
    simulations of OpenEM's own objects, and where the waveguide leaves the plane at an angle and
    the add-on package of Tidy3D, whose mode solver that takes, is not in use."""
    from openem.scene import subpixel
    return is_own(sim) or (bool(spec.angle_theta) and subpixel.averaging() == "native")


def mode_source(sim: td.Simulation, src, grid) -> ModeSource:
    """``td.ModeSource`` -> :class:`openem.model.ModeSource`.

    Any normal. The tangential pair is taken in cyclic order
    ``(t1, t2) = ((ax+1)%3, (ax+2)%3)``: the Yee curl keeps its form under cyclic permutation,
    so the sign table of the TF/SF correction is shared by all three normals (the x normal
    degenerates bitwise into the old implementation; directionality for the y and z normals was
    measured separately).
    """
    from openem.model import ModeSource as _MS

    ax = normal_axis(src.size)
    t1, t2 = cyclic_axes(ax)
    plane = _solve_plane(sim, src, ax)
    cut = guided.cut(sim, grid, plane) if by_our_solver(sim, src.mode_spec) else None
    bb_mismatch = 0.0
    if int(src.num_freqs) != 1:
        bb_mismatch = _check_broadband(sim, src, plane, cut)
    direction = sign_of(src.direction)
    ks = source_plane(grid, ax, src)
    f0 = waveform.central_frequency(src.source_time)

    # **Fully discrete, consistent injection**: the mode of continuous Maxwell is not an
    # eigenmode of Yee + leapfrog, so using it as the TF/SF incident field leaves a backward
    # mode in the difference, and that is the -80 dB floor. The discrete eigenmode is obtained
    # by solving the same transverse operator (ModeSolver already uses Yee forward/backward
    # differences) at ω̃, then inverting the β it returns into k_num.
    f_inj = _freq_eff(f0, float(sim.dt)) if _disc_on() else f0
    comps = _tangential_comps(t1, t2)     # see _TANGENTIAL_COMPS for the table and center/edge
    pl = _Plane.of(ax, ks, direction)
    ctx = _SolveCtx(sim, plane, src, grid, comps,
                    dl_h=float(grid.axes[ax].dl[upstream_h_index(ks, direction)]),
                    half_sign=_half_cell_sign(), cut=cut,
                    slow=_along_a_bend(grid, src, ax, comps))
    prof, n_eff, k_prop, ph = _mode_profile_at(ctx, pl, f_inj)
    slow = ctx.slow
    # Snap-phase compensation on the source plane (2026-09-05): Tidy3D references the mode phase
    # to **the source center the user gave**, x_c, and propagates it to the snapped grid line
    # x_e as e^{iβ·dir·(x_e-x_c)}. We used to reference x_e instead, which gave every downstream
    # field and mode amplitude an extra global phase of β·(x_e-x_c) (a gradient probe on a 2D
    # straight waveguide measured +3.4° = β·0.00442 µm against the point-by-point phase
    # difference from Tidy3D's solver; there is no difference when the source lands exactly on a
    # grid line). Amplitude and power are unaffected, but the adjoint gradient is the small real
    # part of a large complex number, so a few degrees make it 60% wrong (A_box_eps off by
    # 1.61×). Each node of the broadband correction applies this with its own β_k.
    x_e = float(grid.axes[ax].edges[ks])
    x_c = float(src.center[ax]) * UM
    prof = {k: v * np.exp(1j * direction * k_prop * (x_e - x_c) * slow[k]) for k, v in prof.items()}

    n = np.arange(sim.num_time_steps + 1, dtype=np.float64)
    dt = float(sim.dt)
    amp_e = np.asarray(src.source_time.amp_time(n * dt), dtype=np.complex128)
    amp_h = np.asarray(src.source_time.amp_time((n + 0.5) * dt), dtype=np.complex128)

    # ---- Broadband correction terms ----
    # They are only built (_broadband_terms) when the single-profile mismatch exceeds
    # BB_BUILD_MIN; when the mismatch is small enough that no expansion is needed, the
    # correction terms are empty and this degenerates bitwise into single-profile injection.
    bb: dict = {}
    if bb_mismatch > BB_BUILD_MIN:
        bb = _broadband_terms(ctx, pl, x_e - x_c, prof, ph)

    return _MS(
        plane_index=ks, direction=direction, axis=ax,
        ey_inc=np.ascontiguousarray(prof["Ey"]),
        ez_inc=np.ascontiguousarray(prof["Ez"]),
        hy_inc=np.ascontiguousarray(prof["Hy"] * ph["Hy"]),
        hz_inc=np.ascontiguousarray(prof["Hz"] * ph["Hz"]),
        amp_e=np.ascontiguousarray(amp_e), amp_h=np.ascontiguousarray(amp_h),
        n_eff=n_eff, **bb)
