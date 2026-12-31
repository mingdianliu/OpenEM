# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Gradients of a result with respect to the design, for simulations made with :mod:`openem.em`.

    def design(p):                       # p: widths, lengths, positions, permittivities ...
        return em.Simulation(...)

    def objective(data):                 # any real number made from what the monitors return
        return abs(data["out"].amps.sel(direction="+", f=f0, mode_index=0).item()) ** 2

    value, gradient = openem.gradient.value_and_gradient(design, [0.45, 0.22], objective)

One run gives the value. For every mode amplitude, and every field at a point, that the objective
depends on, one more run gives its derivative with respect to the permittivity of all cells at
once (for a mode, one run per band of :data:`BAND`), so the number of runs does not grow with the
number of parameters.

**How.** Let ``E1`` be the field of the run and ``a`` the amplitude of a mode that leaves through a
monitor. Send the same mode back in from the place of the monitor, with the amplitude 1; its field
is ``E2``. The reciprocity theorem (Snyder and Love, Optical Waveguide Theory, chapter 31) then
gives, to first order in a change of the permittivity,

    da = i w eps0 / N  *  integral of  d_eps  E1 . E2  dV,        N = 2 integral of (e x h) . dS

with ``e`` and ``h`` the profile of the mode. For the field at a point ``E2`` comes from a dipole
there. On the Yee grid the integral is a sum over the E samples and their dual volumes, the
derivative in time is ``2 sin(w dt / 2) / dt`` instead of ``w``, and ``N`` is taken with E and H on
the planes where they are; with these the statement holds for the discrete equations themselves.

How the permittivity of a cell follows a parameter is found from the averaging that the time
stepping uses, by central differences: it is a smooth function of the shapes, and no run is needed
for it. The gradient is thus the derivative of the number that the simulation returns on its grid,
not an approximation of the continuous one.

Not covered: objectives of fluxes, of fields over a surface, of diffraction orders and of the
quantities of ports; perfect conductors that move with a parameter; media with a permittivity
tensor. They are refused.
"""

from __future__ import annotations

import dataclasses
import os
from typing import NamedTuple

import numpy as np

from openem.cpml import C_0, EPSILON_0
from openem.grid import YEE_ON_EDGE
from openem.units import UM

__all__ = ["Sensitivity", "sensitivity", "value_and_gradient"]

#: Change of a parameter for the derivative of the permittivity, unless the caller gives one: small
#: against a cell, and large enough that rounding does not matter.
STEP = 1e-4

#: Change of an amplitude, relative to the largest one, for the derivative of the objective.
AMPLITUDE_STEP = 1e-4

#: Frequencies of a mode monitor within this part of each other share a run back from it. The shape
#: of a mode changes with the frequency, and a source has that of the middle of its band.
BAND = 0.01

#: Names of the monitor that records the field in the design region, and of the one that measures
#: the mode sent back.
REGION = "openem design region"
SENT = "openem mode sent back"

E_NAMES = ("Ex", "Ey", "Ez")


class Pull(NamedTuple):
    """An observable that the objective depends on: the monitor, what of it (for a mode monitor
    ``(direction, mode_index)``, for a field monitor the name of the component), and the derivative
    of the objective with respect to the real and, times i, to the imaginary part of it at every
    frequency of the monitor."""

    monitor: object
    what: object
    weight: np.ndarray


def _taking(own: np.ndarray, x: np.ndarray, method: str) -> np.ndarray:
    """The share of every value given at the positions ``own`` in the value at ``x``."""
    if method == "nearest":
        closest = np.searchsorted((own[1:] + own[:-1]) / 2, x, side="left")
        return np.eye(own.size)[closest]
    return np.stack([np.interp(x, own, row) for row in np.eye(own.size)], axis=1)


@dataclasses.dataclass(frozen=True, eq=False)
class Sensitivity:
    """The derivative of an objective with respect to the relative permittivity in a region.

    ``cells`` are the first cell and one past the last cell of the region along x, y and z, and
    ``parts[c]`` holds, for the samples of ``Ex``, ``Ey`` or ``Ez`` in it, the complex weights
    ``(nx, ny, nz, nf)`` over the frequencies ``freqs``: a change ``d`` of the permittivity there
    changes the objective by the real part of the sum of ``weight * d``. ``grid`` is the grid of
    the run.
    """

    value: float
    data: object
    freqs: np.ndarray
    cells: tuple
    parts: dict
    grid: object

    def change(self, d_eps) -> float:
        """What a change of the permittivity does to the objective. ``d_eps(name, freq)`` gives it
        on the samples of the component ``name`` in the region."""
        return float(sum(np.sum(self.parts[name][..., f] * d_eps(name, freq)).real
                         for name in E_NAMES for f, freq in enumerate(self.freqs)))

    def pixels(self, structure) -> np.ndarray:
        """The derivative with respect to every value of the permittivity of a structure of
        :class:`openem.em.CustomMedium`, in the shape of its data: what an optimization of the
        material point by point needs. The simulation has ``subpixel=False``, and no later
        structure covers this one."""
        data = structure.medium.permittivity
        at = [np.asarray(data.coords[a].values, dtype=np.float64) for a in "xyz"]
        out = np.zeros(data.shape)
        for name in E_NAMES:
            x = [(a.edges[:-1] if YEE_ON_EDGE[name][d] else a.centers)[slice(*self.cells[d])] / UM
                 for d, a in enumerate(self.grid.axes)]
            inside = structure.geometry.inside(*np.meshgrid(*x, indexing="ij"))
            weight = np.where(inside, self.parts[name].sum(axis=-1).real, 0.0)
            takes = [_taking(own, x[d], structure.medium.interp_method) for d, own in enumerate(at)]
            out += np.einsum("ijk,ia,jb,kc->abc", weight, *takes, optimize=True)
        return out


# ----------------------------------------------------------------------------- the objective


def _with(data, monitor_name: str, **changed):
    """The data of a run with some arrays of one monitor replaced."""
    return dataclasses.replace(data, data=tuple(
        dataclasses.replace(item, **changed) if item.monitor.name == monitor_name else item
        for item in data.data))


def _derivative(objective, data, item, field: str) -> np.ndarray:
    """The derivatives of the objective with respect to the real part of every entry of one array
    of one monitor, plus i times those with respect to the imaginary part."""
    array = getattr(item, field)
    values = np.asarray(array.values, dtype=np.complex128)
    step = AMPLITUDE_STEP * max(float(np.abs(values).max()), 1e-30)
    out = np.zeros(values.shape, dtype=np.complex128)
    for index in np.ndindex(values.shape):
        for unit in (1.0, 1j):
            ends = []
            for sign in (1.0, -1.0):
                moved = values.copy()
                moved[index] += sign * step * unit
                ends.append(float(objective(_with(data, item.monitor.name,
                                                  **{field: array.copy(data=moved)}))))
            out[index] += unit * (ends[0] - ends[1]) / (2.0 * step)
    return out


def _pulls(objective, data) -> list[Pull]:
    """What the objective depends on. An objective that depends on anything else is refused."""
    from openem.scene.kinds import name_of

    out, base = [], float(objective(data))
    for item in data.data:
        kind, mon = name_of(item.monitor), item.monitor
        if mon.name == REGION:
            continue
        if kind == "ModeMonitor":
            slope = _derivative(objective, data, item, "amps")       # (direction, f, mode)
            for d, direction in enumerate("+-"):
                for m in range(slope.shape[2]):
                    if np.any(slope[d, :, m] != 0.0):
                        out.append(Pull(mon, (direction, m), slope[d, :, m]))
        elif kind == "FieldMonitor" and not any(mon.size):
            for name in mon.fields:
                slope = _derivative(objective, data, item, name).reshape(-1)
                if np.any(slope != 0.0):
                    if name[0] == "H":
                        raise NotImplementedError("the objective depends on a magnetic field; only "
                                                  "electric fields at a point can be used")
                    out.append(Pull(mon, name, slope))
        elif _reads(objective, data, item, base):
            raise NotImplementedError(
                f"the objective depends on the monitor {mon.name!r}, a {kind}"
                f"{'' if kind != 'FieldMonitor' else ' that is not a point'}: gradients are offered "
                "for the amplitudes of mode monitors and for electric fields at a point")
    return out


def _reads(objective, data, item, base: float) -> bool:
    """Whether the objective changes with the arrays of a monitor."""
    import xarray as xr

    names = [f.name for f in dataclasses.fields(item)
             if isinstance(getattr(item, f.name), xr.DataArray)]
    changed = {n: getattr(item, n) * 1.01 for n in names}
    return float(objective(_with(data, item.monitor.name, **changed))) != base


# ------------------------------------------------------------------------------- the runs


def _region_monitor(grid, cells, freqs):
    """The monitor that records E on the cells of the region."""
    from openem import em

    lo = [grid.axes[a].edges[cells[a][0]] / UM for a in range(3)]
    hi = [grid.axes[a].edges[cells[a][1]] / UM for a in range(3)]
    return em.FieldMonitor(center=tuple((p + q) / 2 for p, q in zip(lo, hi)),
                           size=tuple(q - p for p, q in zip(lo, hi)), freqs=tuple(freqs),
                           fields=E_NAMES, colocate=False, name=REGION)


def _field(data, grid, cells) -> dict:
    """E of the region monitor on the samples of the region, ``{name: (nx, ny, nz, nf)}``."""
    out = {}
    for name in E_NAMES:
        array = getattr(data[REGION], name)
        take = []
        for a, letter in enumerate("xyz"):
            x = grid.axes[a]
            want = (x.edges[:-1] if YEE_ON_EDGE[name][a] else x.centers)[slice(*cells[a])]
            have = np.asarray(array[letter].values, dtype=np.float64) * UM
            if x.n == 1:
                take.append(np.zeros(1, dtype=int))
                continue
            i = np.abs(have[None, :] - want[:, None]).argmin(axis=1)
            if np.any(np.abs(have[i] - want) > 1e-3 * float(np.min(x.dl))):
                raise RuntimeError(f"the samples of {name} along {letter} in the design region were "
                                   "not recorded at their places")
            take.append(i)
        out[name] = np.asarray(array.values)[np.ix_(*take, range(array.sizes["f"]))]
    return out


class Back(NamedTuple):
    """A run backwards from an observable: its source, a monitor of what the source sends (None
    for a dipole), and ``scale(data)``, what the product of the two fields has to be multiplied
    with at every frequency, the factor ``i w eps0`` apart."""

    source: object
    sent: object
    scale: object


def _bands(freqs: np.ndarray) -> list[np.ndarray]:
    """The indices of the frequencies that share a run back from a mode monitor."""
    out = []
    for i in np.argsort(freqs):
        if out and freqs[i] <= freqs[out[-1][0]] * (1.0 + BAND):
            out[-1].append(i)
        else:
            out.append([i])
    return [np.array(group) for group in out]


def _back(sim, grid, pull: Pull, at: np.ndarray) -> Back:
    """The run that goes with an observable at the frequencies ``at`` of its monitor.

    A source has the profile that its mode has in the middle of the band. What it sends of the mode
    at each frequency is measured one cell away from it, and taken back to its plane with the
    effective index.
    """
    from openem import em, waveguide
    from openem.scene import guided
    from openem.scene._util import plane_index

    mon = pull.monitor
    freqs = np.atleast_1d(np.asarray(mon.freqs, dtype=np.float64))[at]
    band = float(freqs.max() - freqs.min())
    middle = 0.5 * float(freqs.max() + freqs.min())
    pulse = em.GaussianPulse(freq0=middle, fwidth=max(band, 0.1 * middle))
    if isinstance(pull.what, str):
        source = em.PointDipole(center=mon.center, polarization=pull.what, source_time=pulse)
        return Back(source, None, lambda data: np.full(freqs.size, -1.0))
    direction, index = pull.what
    this = guided.cut(sim, grid, mon)
    normal = this.section.normal
    lines, k = grid.axes[normal].edges / UM, plane_index(grid, normal, mon.center[normal])
    way = -1 if direction == "+" else 1
    places = []
    for line in (lines[k], lines[k + way]):
        places.append(tuple(float(line) if a == normal else c for a, c in enumerate(mon.center)))
    source = em.ModeSource(center=places[0], size=mon.size, mode_spec=mon.mode_spec,
                           mode_index=index, direction="+-"[way < 0], source_time=pulse)
    sent = em.ModeMonitor(center=places[1], size=mon.size, mode_spec=mon.mode_spec,
                          freqs=tuple(freqs), name=SENT)
    flow = np.array([
        # the power of the profiles as they are, E and H each on its plane, in um^2 for the area
        (waveguide.overlap(modes, modes.E, modes.H, conjugate=True)[index, index]
         * guided.through_plane(this, modes, float(f))[index]).real / UM ** 2
        for f, modes in zip(freqs, guided.over_frequencies(this, mon.mode_spec, freqs))])

    def scale(data):
        seen = data[SENT]
        amps = seen.amps.sel(direction="+-"[way < 0]).values[:, index]
        n = seen.n_complex.values[:, index]
        gone = abs(lines[k + way] - lines[k]) * UM
        return np.exp(2j * np.pi * freqs / C_0 * n * gone) / (4.0 * flow * amps)

    return Back(source, sent, scale)


def sensitivity(sim, objective, cells=None, *, run=None) -> Sensitivity:
    """The value of the objective and its derivative with respect to the permittivity.

    Args:
        sim: an :class:`openem.em.Simulation`.
        objective: a function that takes the data of the run and returns a real number.
        cells: the first cell and one past the last cell of the region along x, y and z; by
            default all cells.
        run: what runs a simulation, by default :func:`openem.run`.
    """
    from openem.scene import boundaries

    if any(sim.symmetry):
        raise NotImplementedError("gradients are not offered with symmetry planes: take the "
                                  "symmetry out of the simulation")
    run = run or _run
    grid = boundaries.build_grid(sim)
    cells = tuple(cells or ((0, grid.axes[a].n) for a in range(3)))
    freqs = np.unique(np.concatenate([np.atleast_1d(np.asarray(m.freqs, dtype=np.float64))
                                      for m in sim.monitors if hasattr(m, "freqs")]))
    region = _region_monitor(grid, cells, freqs)
    data = run(sim.updated_copy(monitors=(*sim.monitors, region)))
    ahead = _field(data, grid, cells)
    volume = [v[tuple(slice(*c) for c in cells)] for v in grid.yee_dual_volumes()]
    parts = {name: np.zeros(ahead[name].shape, dtype=np.complex128) for name in E_NAMES}
    dt = float(sim.dt)
    for pull in _pulls(objective, data):
        own = np.atleast_1d(np.asarray(pull.monitor.freqs, dtype=np.float64))
        for at in [np.arange(own.size)] if isinstance(pull.what, str) else _bands(own):
            back = _back(sim, grid, pull, at)
            recorded = _region_monitor(grid, cells, own[at])
            got = run(sim.updated_copy(sources=(back.source,), monitors=(
                recorded, *([back.sent] if back.sent else []))))
            behind = _field(got, grid, cells)
            for m, (f, weight, part) in enumerate(zip(own[at], pull.weight[at], back.scale(got))):
                k = int(np.argmin(np.abs(freqs - f)))
                speed = 2.0 / dt * np.sin(np.pi * f * dt)
                # E is in V/um, the volumes in m^3; a mode has 1 W, a dipole the moment 1 A um
                factor = np.conj(weight) * part * 1j * speed * EPSILON_0 * 1e12
                for v, name in zip(volume, E_NAMES):
                    parts[name][..., k] += factor * v * ahead[name][..., k] * behind[name][..., m]
    return Sensitivity(float(objective(data)), data, freqs, cells, parts, grid)


def _run(sim):
    from openem.nb import backend

    # a folder per process: two that run at the same time must not share their files
    return backend.run(sim, task_name=f"gradient-{os.getpid()}", verbose=False)


# ----------------------------------------------------------------------------- parameters


def _permittivity(sim, freqs) -> dict:
    """``{(component, frequency): array}`` of a simulation, once where nothing depends on the
    frequency."""
    from openem.scene import media

    if media.has_tensor(sim):
        raise NotImplementedError("gradients are not offered with a permittivity tensor")
    if media.has_pec(sim):
        sim = media.pec_free_sim(sim)
    fixed = media.is_freq_independent(sim)
    out = {}
    for name in E_NAMES:
        for i, f in enumerate(freqs):
            out[name, f] = (out[name, freqs[0]] if fixed and i
                            else media.epsilon_complex(sim, name, float(f)))
    return out


def _conductors(sim) -> list:
    from openem.scene.poles import is_pec_like

    return [st for st in sim.structures if is_pec_like(st.medium)]


def value_and_gradient(design, params, objective, *, step=STEP, run=None):
    """The objective and its derivatives with respect to the parameters of a design.

    Args:
        design: a function that takes the parameters, an array, and returns an
            :class:`openem.em.Simulation`. What changes with them is the shapes and the media;
            the domain, the sources and the monitors stay, and the grid is kept as it is for
            ``params``.
        params: the parameters, in any units.
        objective: a function that takes the data of the run and returns a real number.
        step: by how much each parameter is changed to see how the permittivities follow, one
            number or one per parameter. The default gives the slope at the point itself. On a
            coarse grid the result ripples as a face moves through a cell, and the slope at a
            point can then point away from the trend; a step of up to one cell takes the mean
            slope of the permittivity over that distance instead. For the gap in
            ``examples/04_gradient.py`` (cells of 25 nm) the slope at the point is -0.11 per um and
            the trend over a cell to either side 0.64; with a step of one cell the gradient is
            0.59.
        run: what runs a simulation, by default :func:`openem.run`.

    Returns:
        ``(value, gradient)``, the gradient with the shape of ``params``.
    """
    from openem import em

    params = np.array(params, dtype=np.float64)
    steps = np.broadcast_to(np.asarray(step, dtype=np.float64), params.shape)
    sim = design(params.copy())
    pinned = em.GridSpec.from_grid(sim.grid)
    sim = sim.updated_copy(grid_spec=pinned)
    freqs = np.unique(np.concatenate([np.atleast_1d(np.asarray(m.freqs, dtype=np.float64))
                                      for m in sim.monitors if hasattr(m, "freqs")]))

    changes = []                                 # per parameter {(component, f): (cells, slope)}
    lo, hi = np.array(sim.grid.num_cells), np.zeros(3, dtype=int)
    for index in np.ndindex(params.shape):
        ends = []
        for sign in (1.0, -1.0):
            moved = params.copy()
            moved[index] += sign * steps[index]
            other = design(moved).updated_copy(grid_spec=pinned)
            for what in ("size", "center", "sources", "monitors", "boundary_spec", "symmetry"):
                if getattr(other, what) != getattr(sim, what):
                    raise NotImplementedError(f"the {what} of the simulation changes with parameter "
                                              f"{index}: only shapes and media may")
            if _conductors(other) != _conductors(sim):
                raise NotImplementedError(f"a perfect conductor changes with parameter {index}; the "
                                          "field at its surface has no derivative on the grid")
            ends.append(_permittivity(other, freqs))
        slopes = {}
        for key, plus in ends[0].items():
            slope = (plus - ends[1][key]) / (2.0 * steps[index])
            where = np.nonzero(slope)
            slopes[key] = (where, slope[where])
            for a, i in enumerate(where):
                if i.size:
                    lo[a], hi[a] = min(lo[a], i.min()), max(hi[a], i.max() + 1)
        changes.append(slopes)

    if np.any(hi <= lo):                         # nothing in the grid follows the parameters
        value = float(objective((run or _run)(sim)))
        return value, np.zeros(params.shape)
    cells = tuple((int(a), int(b)) for a, b in zip(lo, hi))
    found = sensitivity(sim, objective, cells, run=run)
    gradient = np.zeros(params.shape)
    for index, slopes in zip(np.ndindex(params.shape), changes):
        for f, freq in enumerate(freqs):
            for name in E_NAMES:
                where, slope = slopes[name, freq]
                here = tuple(i - a for i, a in zip(where, lo))
                gradient[index] += float(np.sum(found.parts[name][(*here, f)] * slope).real)
    return found.value, gradient
