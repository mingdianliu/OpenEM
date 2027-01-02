# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Gradients of a result with respect to the design, for simulations made with :mod:`openem.em`.

    def design(p):                       # p: widths, lengths, positions, permittivities ...
        return em.Simulation(...)

    def objective(data):                 # any real number made from what the monitors return
        return abs(data["out"].amps.sel(direction="+", f=f0, mode_index=0).item()) ** 2

    value, gradient = openem.gradient.value_and_gradient(design, [0.45, 0.22], objective)

One run gives the value, and one more the derivative with respect to the permittivity of all cells
at once, however many parameters there are and however many numbers the objective is made from.
(Frequencies that lie closer together than a pulse of moderate length can tell apart need further
runs: see :func:`_groups`.)

**What an objective may use**: the amplitudes of mode monitors, the power through flux monitors
(planes and closed boxes), the fields of field monitors at points and on lines, planes and volumes,
the amplitudes and powers of the orders of diffraction monitors; what :mod:`openem.rf` makes of the
voltages of lumped ports (``ports=Ports(...)``); and the far field of what a closed box surrounds
(``far_fields=...``).

**What a parameter may change**: the shape and the place of a body, its permittivity, conductivity
and poles, the entries of a permittivity tensor, and the shape of a perfect conductor that gets the
conformal treatment (:mod:`openem.scene.conformal`). The simulation may have several sources, a
phase from one period to the next, and planes of symmetry: a structure drawn on one side of a plane
counts together with its mirror image.

**How.** Everything these monitors return is made from the phasors of the field samples of the
grid. :mod:`openem.pullback` turns the derivative of the objective with respect to the monitor
data into its derivative ``w`` with respect to every one of these samples. Let ``E1`` be the field
of the run, and ``E2`` that of a run with a current ``conj(w) / V`` at every sample of E and a
magnetic current ``-conj(w) / V`` at every sample of H, ``V`` the volume that belongs to the sample.
The reciprocity theorem (Snyder and Love, Optical Waveguide Theory, chapter 31) then gives, to
first order in a change of the permittivity,

    dJ = Re( -i W eps0 * sum over the samples of  d_eps  E1 . E2  V )

On the Yee grid this holds for the discrete equations themselves, with the three things the time
stepping changes: the derivative in time is ``W = 2 sin(w dt / 2) / dt`` instead of ``w``; the
volumes of samples in an absorbing layer are complex, stretched as the layer stretches the
coordinates; and a medium that depends on the frequency is seen at ``2 tan(w dt / 2) / dt``.

How the permittivity of a cell follows a parameter is found from the averaging that the time
stepping uses, by central differences: it is a smooth function of the shapes, and no run is needed
for it. The gradient is thus the derivative of the number that the simulation returns on its grid,
not an approximation of the continuous one.

Two cases are less exact. At the surface of a body with a permittivity tensor the averaging over
neighbouring samples has no exact transpose (0.3 to 1 % of the largest derivative), and a conductor
that moves changes which samples it covers (up to 1.4 % on a sphere).

Taken as fixed: the profile of a mode source or a mode monitor, so what changes with a parameter must
not lie on its plane; and the strength of an absorbing layer, which follows from the mean
permittivity inside the layer. A body that runs into the layer changes it a little with every
parameter: 2e-4 of the derivative with 12 layers, up to 1 % with 8.

Not covered, and refused: objectives of recorded time signals; the shape of a body with a
permittivity tensor and the magneto-optic entries of one; metal sheets and staircased conductors that
move; media that are nonlinear or vary in time; plane waves of a fixed angle.
"""

from __future__ import annotations

import dataclasses
import os

import numpy as np

from openem import pullback
from openem.cpml import EPSILON_0, MU_0
from openem.grid import YEE_ON_EDGE
from openem.pullback import E_NAMES
from openem.scene.kinds import pinned_grid
from openem.units import UM

__all__ = ["Ports", "Sensitivity", "sensitivity", "value_and_gradient"]

#: Change of a parameter for the derivative of the permittivity, unless the caller gives one: small
#: against a cell, and large enough that rounding does not matter.
STEP = 1e-4

#: Change of a number the monitors return, relative to the largest of its array, for the derivative
#: of the objective.
DATA_STEP = 1e-4

#: Up to this many numbers the objective is differentiated by changing each of them; with more it
#: has to be written with ``autograd.numpy``, or to come with its derivative.
MANY = 4000

#: Width of the pulses of a run backwards, relative to their frequency: at most.
WIDTH = 0.1

#: Distance between the frequencies of one run backwards, in widths of its pulses: at least.
APART = 1.5

#: Name of the monitor that records the field in the design region.
REGION = "openem design region"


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
    changes the objective by the real part of the sum of ``weight * d``. Where the permittivity
    depends on the frequency, it is to be taken at ``seen``, the frequencies at which the time
    stepping sees it, a little above ``freqs``. In a simulation with permittivity tensors
    ``parts["Dx", "Dy"]`` and so on are the weights of a change of the inverse tensor, at the samples
    of the component of the first letter, for the cells whose field is found with it (NaN where a
    source or what the objective reads is beside the sample). With conductors in the conformal
    treatment ``parts["Hx"]`` and so on are the weights of the part of the cell faces outside them.
    ``grid`` is the grid of the run.
    """

    value: float
    data: object
    freqs: np.ndarray
    seen: np.ndarray
    cells: tuple
    parts: dict
    grid: object

    def change(self, d_eps) -> float:
        """What a change of the permittivity does to the objective. ``d_eps(name, freq)`` gives it
        on the samples of the component ``name`` in the region."""
        return float(sum(np.sum(self.parts[name][..., f] * d_eps(name, freq)).real
                         for name in E_NAMES for f, freq in enumerate(self.seen)))

    def per_sample(self, what: str = "permittivity") -> dict:
        """The derivative with respect to the permittivity, or to the conductivity (S/um), of every
        sample of ``Ex``, ``Ey`` and ``Ez`` in the region, when it changes alike at all
        frequencies: ``{name: (nx, ny, nz)}``. The sum over some samples is the derivative with
        respect to a change that all of them share."""
        if what not in ("permittivity", "conductivity"):
            raise ValueError(f"what is 'permittivity' or 'conductivity', not {what!r}")
        per_unit = (np.ones(self.seen.size) if what == "permittivity"
                    else 1j / (2.0 * np.pi * self.seen * EPSILON_0 * UM))
        return {name: (self.parts[name] @ per_unit).real for name in E_NAMES}

    def pixels(self, structure, what: str = "permittivity") -> np.ndarray:
        """The derivative with respect to every value of the permittivity, or of the conductivity,
        of a structure of :class:`openem.em.CustomMedium`, in the shape of its data: what an
        optimization of the material point by point needs. The simulation has ``subpixel=False``,
        and no later structure covers this one."""
        data, weights = getattr(structure.medium, what), self.per_sample(what)
        at = [np.asarray(data.coords[a].values, dtype=np.float64) for a in "xyz"]
        out = np.zeros(data.shape)
        for name in E_NAMES:
            x = [(a.edges[:-1] if YEE_ON_EDGE[name][d] else a.centers)[slice(*self.cells[d])] / UM
                 for d, a in enumerate(self.grid.axes)]
            inside = structure.geometry.inside(*np.meshgrid(*x, indexing="ij"))
            weight = np.where(inside, weights[name], 0.0)
            takes = [_taking(own, x[d], structure.medium.interp_method) for d, own in enumerate(at)]
            out += np.einsum("ijk,ia,jb,kc->abc", weight, *takes, optimize=True)
        return out


# ----------------------------------------------------------------------------- the objective


#: The arrays of the monitor data that an objective may use.
ARRAYS = {"ModeData": ("amps",), "FluxData": ("flux",), "DiffractionData": ("Etheta", "Ephi"),
          "FieldData": (*pullback.E_NAMES, *pullback.H_NAMES),
          "PatternData": ("Etheta", "Ephi", "directivity", "radiated_power")}


def _with(data, monitor_name: str, **changed):
    """The data of a run with some arrays of one monitor replaced."""
    return dataclasses.replace(data, data=tuple(
        dataclasses.replace(item, **changed) if item.monitor.name == monitor_name else item
        for item in data.data))


def _own(data, far_fields=()):
    """The data that the objective is given: without those of the monitors that were added for the
    gradient, and with the patterns of ``far_fields``."""
    from openem import farfield

    return dataclasses.replace(data, data=(
        *(item for item in data.data
          if item.monitor.name != REGION and not item.monitor.name.startswith(pullback.NEAR)),
        *(farfield.pattern_data(data, record) for record in far_fields)))


def _arrays(item) -> dict:
    import xarray as xr

    held = {f.name: getattr(item, f.name) for f in dataclasses.fields(item)}
    return {name: array for name, array in held.items() if isinstance(array, xr.DataArray)}


def _value(objective, *args) -> float:
    out = float(objective(*args))
    if not np.isfinite(out):
        raise ValueError(f"the objective is {out}")
    return out


def _numbers(function, values: np.ndarray) -> np.ndarray:
    """Which of the ``values`` the function depends on, as places in the raveled array: halves of
    them are changed until single ones are left. One more than :data:`MANY` when there are more."""
    rng = np.random.default_rng(0)
    base, flat = _value(function, values), np.ravel(values)
    change = 0.01 * max(float(np.abs(flat).max(initial=0.0)), 1e-30) * rng.normal(size=flat.size)
    if np.iscomplexobj(flat):
        change = change * np.exp(2j * np.pi * rng.random(flat.size))
    found, parts = [], [np.arange(flat.size)]
    while parts and len(found) <= MANY:
        part = parts.pop()
        moved = flat.copy()
        moved[part] += change[part]
        if part.size and float(function(moved.reshape(values.shape))) != base:
            if part.size == 1:
                found.append(int(part[0]))
            else:
                parts += np.array_split(part, 2)
    return np.array(sorted(found), dtype=int)


def _by_differences(function, values: np.ndarray, places: np.ndarray) -> np.ndarray:
    """The slopes (:mod:`openem.pullback`) of a function of an array with respect to the numbers at
    ``places``, by central differences."""
    out = np.zeros(values.size, dtype=np.complex128)
    step = DATA_STEP * max(float(np.abs(values).max(initial=0.0)), 1e-30)
    for i in places:
        for unit in (1.0, 1j) if np.iscomplexobj(values) else (1.0,):
            ends = []
            for sign in (1.0, -1.0):
                moved = np.array(values).reshape(-1)
                moved[i] += sign * step * unit
                ends.append(float(function(moved.reshape(values.shape))))
            out[i] += unit * (ends[0] - ends[1]) / (2.0 * step)
    return out.reshape(values.shape)


class _Followed:
    """An array of monitor data whose ``values`` autograd follows. ``at`` holds the place in them
    of every entry, so that choosing by coordinate works as for the array itself."""

    CHOICES = ("sel", "isel", "squeeze", "transpose", "__getitem__")

    def __init__(self, flat, at):
        self._flat, self._at = flat, at

    @property
    def values(self):
        return self._flat[self._at.values]

    def item(self):
        return self._flat[self._at.item()]

    def _choice(self, name, *args, **kw):
        import xarray as xr

        out = getattr(self._at, name)(*args, **kw)
        return _Followed(self._flat, out) if isinstance(out, xr.DataArray) else out

    def __getitem__(self, key):
        return self.coords[key] if isinstance(key, str) else self._choice("__getitem__", key)

    def __getattr__(self, name):
        if name in _Followed.CHOICES:
            return lambda *args, **kw: self._choice(name, *args, **kw)
        if name in ("coords", "dims", "shape", "sizes", "size", "ndim") or name in self._at.dims:
            return getattr(self._at, name)
        raise AttributeError(f"with autograd use .values and the functions of autograd.numpy; "
                             f".{name} of the array is not followed")


class _FollowedData:
    """The data of a run in which some arrays are :class:`_Followed`; everything else is as in the
    data themselves."""

    def __init__(self, data, arrays: dict):
        self._data, self._arrays = data, arrays

    def __getitem__(self, monitor: str):
        mine = {name: a for (m, name), a in self._arrays.items() if m == monitor}
        return _FollowedItem(self._data[monitor], mine) if mine else self._data[monitor]

    def __getattr__(self, name):
        return getattr(self._data, name)


class _FollowedItem(_FollowedData):
    def __getattr__(self, name):
        return self._arrays[name] if name in self._arrays else getattr(self._data, name)


def _by_autograd(objective, data, reads: dict) -> dict:
    """The same as :func:`_by_differences`, for an objective written with ``autograd.numpy``."""
    import autograd

    def flat(*parts):
        followed = {}
        for (monitor, name), part in zip(reads, parts):
            array = getattr(data[monitor], name)
            at = array.copy(data=np.arange(array.size).reshape(array.shape))
            followed[monitor, name] = _Followed(part, at)
        return objective(_FollowedData(data, followed))

    given = [np.ravel(v) for v in reads.values()]
    found = autograd.grad(flat, argnum=tuple(range(len(given))))(*given)
    # autograd returns dJ/dRe - i dJ/dIm
    return {key: np.conj(np.asarray(g)).reshape(reads[key].shape).astype(np.complex128)
            for key, g in zip(reads, found)}


def _slopes_of_data(objective, data, given=None) -> dict:
    """The slopes of the objective with respect to the monitor data, ``{(monitor, array): ...}``:
    those the caller gives, or by differences, or, when it depends on too many numbers, by autograd.
    What does not come from differences is held against one."""
    base = _value(objective, data)
    reads, places = {}, {}
    for item in data.data:
        for name, array in _arrays(item).items():
            key = item.monitor.name, name

            def function(values, key=key, array=array):
                return objective(_with(data, key[0], **{key[1]: array.copy(data=values)}))

            values = np.asarray(array.values)
            if np.isfinite(values).all() and (found := _numbers(function, values)).size:
                reads[key], places[key] = values, (function, found)
    for monitor, name in reads:
        item = data[monitor]
        if name not in ARRAYS.get(type(item).__name__, ()):
            raise NotImplementedError(
                f"the objective depends on {name} of the monitor {monitor!r}, a "
                f"{type(item).__name__}: gradients are offered for "
                + ", ".join(f"{'/'.join(v)} of {k}" for k, v in ARRAYS.items()))
        spec = getattr(item.monitor, "apodization", None)
        if spec is not None and (spec.start is not None or spec.end is not None):
            raise NotImplementedError(f"the objective depends on the monitor {monitor!r}, which has an "
                                      "apodization: gradients are offered without one")
    if given is None and sum(found.size for _, found in places.values()) <= MANY:
        return {key: _by_differences(function, reads[key], found)
                for key, (function, found) in places.items()}
    if given is not None:
        out = {key: np.asarray(v, dtype=np.complex128) for key, v in given(data).items()}
        wrong = [k for k, v in reads.items() if k not in out or out[k].shape != v.shape]
        if wrong:
            raise ValueError(f"the slopes given do not have {wrong}, or not in the shape of the data")
        out = {key: out[key] for key in reads}
    else:
        try:
            out = _by_autograd(objective, data, reads)
        except Exception as error:
            raise NotImplementedError(
                f"the objective {base:.6g} depends on more than {MANY} numbers, too many to change "
                "each of them. Write it with autograd.numpy, on the .values of the arrays and without "
                "float(), or give its derivative with the argument slopes "
                f"(autograd said: {type(error).__name__}: {error})") from error
    _check_slopes(objective, data, reads, out)
    return out


def _check_slopes(objective, data, reads: dict, slopes: dict) -> None:
    """The slopes against one central difference in which all numbers change."""
    rng, change, want, ends = np.random.default_rng(1), {}, 0.0, []
    for key, values in reads.items():
        d = rng.normal(size=values.shape) + (1j * rng.normal(size=values.shape)
                                             if np.iscomplexobj(values) else 0.0)
        change[key] = DATA_STEP * d * np.abs(values)
        want += float(np.sum(np.conj(slopes[key]) * change[key]).real)
    for sign in (1.0, -1.0):
        moved = data
        for (monitor, name), values in reads.items():
            array = getattr(data[monitor], name)
            moved = _with(moved, monitor, **{name: array.copy(data=values + sign * change[monitor, name])})
        ends.append(float(objective(moved)))
    size = sum(float(np.sum(np.abs(slopes[k]) * np.abs(change[k]))) for k in reads)
    if abs((ends[0] - ends[1]) / 2.0 - want) > 1e-3 * abs(want) + 1e-6 * size:
        raise ValueError(f"the derivative of the objective is not that of its values: along one "
                         f"change of the data {want:.6e} instead of {(ends[0] - ends[1]) / 2.0:.6e}")


# ------------------------------------------------------------------------------- the runs


@dataclasses.dataclass(frozen=True, eq=False)
class Ports:
    """Runs driven through lumped ports, for an objective of what :func:`openem.rf.solve` returns:
    S-parameters, impedances, voltages and currents (:class:`openem.rf.PortData`).

    Args:
        ports: The :class:`openem.rf.LumpedPort` objects. They do not follow the parameters.
        freqs: Frequencies of the port quantities, in Hz.
        drive: Names of the ports to drive, by default all of them: a run, and one backwards, each.
        source_time: The pulse; by default that of :func:`openem.rf.default_source_time`.
        together: Drive them in one run, as :func:`openem.rf.solve_together` does; the objective
            is then one of an :class:`openem.rf.ActiveData`.
        delays, feeds: ``{port name: seconds}`` and ``{port name: complex}``, for ``together`` only.
    """

    ports: tuple
    freqs: tuple
    drive: tuple | None = None
    source_time: object = None
    together: bool = False
    delays: dict | None = None
    feeds: dict | None = None

    def simulations(self, sim) -> dict:
        """The simulation of every run by the name of its driven port; ``None`` for the only one."""
        from openem import rf
        from openem.scene.kinds import library

        if any(isinstance(p, rf.WavePort) for p in self.ports):
            raise NotImplementedError("gradients are those of lumped ports: with a mode source and mode "
                                      "monitors in place of wave ports the same structure has them")
        pulse = self.source_time or rf.default_source_time(self.freqs, library(sim))
        names = ([p.name for p in self.ports] if self.drive is None
                 else [self.drive] if isinstance(self.drive, str) else list(self.drive))
        if self.together:
            return {None: rf.attach(sim, self.ports, drive=names, source_time=pulse, delays=self.delays,
                                    feeds=self.feeds, freqs=self.freqs)}
        return {name: rf.attach(sim, self.ports, drive=name, source_time=pulse, freqs=self.freqs)
                for name in names}

    def collect(self, datas: dict):
        from openem import rf

        if self.together:
            return rf.collect_together(self.ports, self.freqs, datas[None])
        return rf.collect(self.ports, self.freqs, datas)

    def slopes(self, objective, result, name) -> tuple:
        """The port voltages of the run ``name`` with their slopes, and the objective as a function
        of the data of its monitors alone."""
        from openem import rf

        if self.together:
            v = result.v
            return (v, lambda v: objective(rf.with_voltages(result, v)),
                    lambda data: objective(dataclasses.replace(result, sim_data=data)))
        v = result.v[name]
        return (v, lambda v: objective(rf.with_voltages(result, {**result.v, name: v})),
                lambda data: objective(dataclasses.replace(
                    result, sim_data={**result.sim_data, name: data})))


def _frequencies(sim, ports=None) -> np.ndarray:
    return np.unique(np.concatenate([
        *(pullback.frequencies(m) for m in sim.monitors if hasattr(m, "freqs")),
        *([] if ports is None else [np.atleast_1d(np.asarray(ports.freqs, dtype=np.float64))])]))


def _layers(sim, grid, blocks) -> dict:
    """The coefficients of the absorbing layers, ``{(axis, side): ...}``, as the time stepping has
    them; empty when none of the ``blocks`` of cells reaches into a layer."""
    from openem.scene import build as scene

    ends = [[int(n) for n in sides] for sides in sim.num_pml_layers]
    if not any(lo < low or hi > x.n - high for cells in blocks
               for (lo, hi), (low, high), x in zip(cells, ends, grid.axes)):
        return {}
    return scene.from_simulation(sim).pml


def _volumes(grid, layers: dict, dt: float, freq: float) -> dict:
    """What the volume (m^3) of every sample of a component is made of at one frequency, its sizes
    along x, y and z: stretched in the absorbing layers as the recursion of the layer
    (:func:`openem.cpml.recursion_coeffs`) stretches the coordinates there."""
    turn = np.exp(2j * np.pi * freq * dt)
    lines = []
    for a, x in enumerate(grid.axes):
        sizes = {"E": x.dl_inside.astype(np.complex128), "H": x.dl.astype(np.complex128)}
        for side in ("lo", "hi"):
            layer = layers.get((a, side))
            if layer is None:
                continue
            cells = slice(0, layer.num_layers) if side == "lo" else slice(x.n - layer.num_layers, x.n)
            for at, size in sizes.items():
                inverse = getattr(layer, f"inv_kappa_{at}")
                a_, b_ = getattr(layer, f"a_{at}"), getattr(layer, f"b_{at}")
                size[cells] /= inverse + a_ / (1.0 - b_ * turn)
        lines.append(sizes)
    # a sample on a grid line has the size between the middles of the cells, where E is updated
    return {name: [lines[a]["E" if YEE_ON_EDGE[name][a] else "H"] for a in range(3)]
            for name in (*pullback.E_NAMES, *pullback.H_NAMES)}


def _volume(sizes: list, start, shape) -> np.ndarray:
    x, y, z = (size[lo:lo + n] for size, lo, n in zip(sizes, start, shape))
    return x[:, None, None] * y[None, :, None] * z[None, None, :]


def _groups(freqs: np.ndarray, run_time: float) -> list[tuple[np.ndarray, float]]:
    """How the frequencies share the runs backwards: for each run the indices of its frequencies
    and the width of its pulses, one pulse around every frequency.

    The frequencies of a run are at least :data:`APART` widths apart, so that the pulses can be told
    apart (:func:`_pulses`), and the pulses are not longer than the run was."""
    freqs = np.asarray(freqs)
    order = np.argsort(freqs)
    gaps = np.diff(freqs[order]) / APART
    # a pulse lasts for about ten times 1 / (2 pi width)
    least = 10.0 / (2.0 * np.pi * run_time)
    widest = WIDTH * float(freqs.min())
    width = min(widest, max(least, float(gaps.min()))) if gaps.size else widest
    runs: list[list[int]] = []
    for i in order:
        for group in runs:
            if freqs[i] - freqs[group[-1]] >= APART * width * (1.0 - 1e-9):
                group.append(i)
                break
        else:
            runs.append([i])
    return [(np.array(group), width) for group in runs]


def _pulses(freqs, width: float, dt: float, steps: int) -> tuple[list, np.ndarray, np.ndarray]:
    """One pulse around each frequency; the matrix ``(frequencies, pulses)`` that turns the currents
    wanted at the frequencies into the strengths of the pulses, every one of which has a part at the
    other frequencies too; and what the fields of the run, which count per spectrum of its first
    pulse, have to be multiplied with. The run holds the same amount of every frequency."""
    from openem import em, waveform

    pulses = [em.GaussianPulse(freq0=float(f), fwidth=width) for f in freqs]
    times = np.arange(steps + 1) * dt
    tables = [waveform.sample(p, dt, steps).amp_int for p in pulses]
    there = np.array([[np.sum(t * np.exp(2j * np.pi * f * times)) for f in freqs] for t in tables])
    return pulses, np.linalg.inv(there / there[0, 0]), there[0] / there[0, 0]


def _source(grid, slope, values: np.ndarray, pulse):
    """The source with a current density at every sample of a block: ``values`` in A/um^2 at those
    of E, in V/um^2 at those of H."""
    from openem import em

    at, center, size = [], [], []
    for a, (x, lo, n) in enumerate(zip(pullback.places(grid, slope.name), slope.start, values.shape)):
        own = x[lo:lo + n] / UM
        if grid.axes[a].n == 1:
            at.append(np.zeros(1))
            # along an axis without a size every sample counts as one on the plane of the domain
            center.append(float(grid.axes[a].edges[0] / UM if grid.axes[a].is_flat else own[0]))
            size.append(0.0)
            continue
        # the data reach a little beyond the samples, so that rounding cannot leave one out
        edge = 0.2 * float(grid.axes[a].dl.min()) / UM
        center.append(float(own[0] + own[-1]) / 2)
        size.append(float(own[-1] - own[0]) + edge)
        at.append(np.concatenate([[own[0] - edge], own, [own[-1] + edge]]) - center[-1])
        values = np.concatenate([values.take([0], a), values, values.take([-1], a)], axis=a)
    array = em.ScalarFieldDataArray(values[..., None], coords=dict(
        x=at[0], y=at[1], z=at[2], f=[pulse.freq0]))
    return em.CustomCurrentSource(center=tuple(center), size=tuple(size), source_time=pulse,
                                  current_dataset=em.FieldDataset(**{slope.name: array}))


def _trimmed(slope):
    """A block without its outer planes that hold nothing; None for one that holds nothing."""
    start, values = list(slope.start), slope.values
    for a in range(3):
        held = np.flatnonzero(np.any(values != 0.0, axis=tuple(d for d in range(4) if d != a)))
        if not held.size:
            return None
        values = np.take(values, np.arange(held[0], held[-1] + 1), axis=a)
        start[a] += int(held[0])
    return slope._replace(start=tuple(start), values=values)


def _has_tensor(sim) -> bool:
    from openem.scene import media

    return media.has_tensor(sim)


def _refuse_unsupported(sim) -> None:
    """Fail where the time stepping is not linear and the same at all times, or has no transpose."""
    from openem.scene import tensors

    if tensors.wanted(sim):
        raise NotImplementedError("gradients are not offered with OPENEM_AVERAGING=tensor: what the "
                                  "couplings between the cells do to the objective is not worked out")
    parts = [sim.medium, *(st.medium for st in sim.structures)]
    for spec, what in (("modulation_spec", "vary in time"), ("nonlinear_spec", "are nonlinear")):
        if any(getattr(m, spec, None) is not None for m in parts):
            raise NotImplementedError(f"gradients are not offered with media that {what}")
    if any(getattr(m, "is_magnetic", False) for m in parts):
        raise NotImplementedError("gradients are not offered with media that have a permeability")
    if any(type(getattr(s, "angular_spec", None)).__name__ == "FixedAngleSpec" for s in sim.sources):
        raise NotImplementedError("gradients are not offered with a plane wave of a fixed angle "
                                  "(FixedAngleSpec): its phase from one cell to the next goes with the "
                                  "frequency. Use FixedInPlaneKSpec, the default")


def _backwards(sim):
    """The simulation for the runs backwards: the same grid and media, the wave vector of periodic
    boundaries and the axis of magneto-optic media turned round, and no symmetry, since the currents
    need not have it."""
    from openem import em

    def turned_round(medium):
        if type(medium).__name__ != "FullyAnisotropicMedium":
            return medium
        return medium.updated_copy(conductivity=np.transpose(medium.conductivity))

    sides = {}
    for a in "xyz":
        both = getattr(sim.boundary_spec, a)
        if isinstance(both.minus, em.BlochBoundary):
            turned = em.BlochBoundary(bloch_vec=-both.minus.bloch_vec)
            sides[a] = em.Boundary(minus=turned, plus=turned)
    media = {}
    if _has_tensor(sim):
        media = dict(medium=turned_round(sim.medium), structures=tuple(
            st.updated_copy(medium=turned_round(st.medium)) for st in sim.structures))
    # uniform cells counted from a plane of symmetry may reach beyond the domain
    size = list(sim.size)
    for d, (lines, layers) in enumerate(zip(sim.grid.boundaries.to_list, sim.num_pml_layers)):
        length = float(lines[len(lines) - 1 - layers[1]] - lines[layers[0]])
        if sim.symmetry[d] and length > size[d] * (1 + 1e-9):
            size[d] = length
    return sim.updated_copy(symmetry=(0, 0, 0), normalize_index=0 if sim.sources else None, **media,
                            size=tuple(size), grid_spec=em.GridSpec.from_grid(sim.grid),
                            boundary_spec=sim.boundary_spec.updated_copy(**sides))


def sensitivity(sim, objective, cells=None, *, ports=None, far_fields=(), slopes=None, run=None
                ) -> Sensitivity:
    """The value of the objective and its derivative with respect to the permittivity.

    Args:
        sim: an :class:`openem.em.Simulation`.
        objective: a function that takes the data of the run and returns a real number. One that
            depends on more than :data:`MANY` numbers is to be written with ``autograd.numpy`` on
            the ``values`` of the arrays (choosing with ``sel`` and ``isel`` is fine), or given
            with ``slopes``.
        cells: the first cell and one past the last cell of the region along x, y and z; by
            default all cells.
        ports: a :class:`Ports`, for a simulation without sources that is driven through ports. The
            objective is then given an :class:`openem.rf.PortData`, or an
            :class:`openem.rf.ActiveData`, whose ``sim_data`` hold the data of the monitors.
        far_fields: records of closed boxes (:func:`openem.farfield.box`) whose monitors are in
            the simulation. The data then have a :class:`openem.farfield.PatternData` under the
            name of each.
        slopes: the derivative of the objective, a function that takes the data of the run and
            returns ``{(name of the monitor, name of the array): values}`` with ``dJ/dRe z +
            i dJ/dIm z`` for every number ``z`` of the array.
        run: what runs a simulation, by default :func:`openem.run`.
    """
    from openem import farfield
    from openem.scene import boundaries, conformal, mirror

    if ports is not None and slopes is not None:
        raise ValueError("with ports the slopes of the objective cannot be given")
    _refuse_unsupported(sim)
    run = run or _run
    sim = mirror.complete(sim.updated_copy(grid_spec=pinned_grid(sim)))
    grid = boundaries.build_grid(sim)
    cells = tuple(cells or ((0, grid.axes[a].n) for a in range(3)))
    freqs = _frequencies(sim, ports)
    tensor, cut = _has_tensor(sim), conformal.wanted(sim)
    added = [*pullback.extra_monitors(sim, grid), *_recorded(grid, cells, freqs, tensor or cut)]
    if ports is not None:
        added += pullback.port_monitors(grid, ports.ports, ports.freqs)
    sims = {None: sim} if ports is None else ports.simulations(sim)
    datas = {name: run(one.updated_copy(monitors=(*one.monitors, *added))) for name, one in sims.items()}
    owns = {name: _own(data, far_fields) for name, data in datas.items()}
    result = owns[None] if ports is None else ports.collect(owns)
    value = _value(objective, result)

    shape = tuple(hi - lo for lo, hi in cells)
    pairs = [(a, b) for a in pullback.D_NAMES for b in pullback.D_NAMES] if tensor else []
    parts = {name: np.zeros((*shape, freqs.size), dtype=np.complex128)
             for name in (*E_NAMES, *(pullback.H_NAMES if cut else ()), *pairs)}
    for name, data in datas.items():
        blocks, of_data = [], objective
        if ports is not None:
            v, of_volts, of_data = ports.slopes(objective, result, name)
            slope = _by_differences(of_volts, v, np.arange(v.size))
            pulse = sims[name].sources[0].source_time
            blocks += pullback.of_ports(grid, data, ports.ports, np.asarray(ports.freqs, dtype=float),
                                        pulse, float(sim.dt), v, slope)
        found: dict = {}
        for (monitor, array), slope in _slopes_of_data(of_data, owns[name], slopes).items():
            found.setdefault(monitor, {})[array] = slope
        for record in far_fields:
            on_faces = farfield.slopes_of_faces(data, record, found.pop(record["name"], {}))
            for (monitor, array), slope in on_faces.items():
                there = found.setdefault(monitor, {})
                there[array] = there.get(array, 0.0) + slope
        blocks += [b for monitor, arrays in found.items()
                   for b in pullback.slopes(sim, grid, data, data[monitor], arrays)]
        _add(parts, sim, grid, cells, freqs, data, blocks, run, ports)
    return Sensitivity(value, result, freqs, _seen(freqs, float(sim.dt)), cells, parts, grid)


def _recorded(grid, cells, freqs, magnetic: bool) -> list:
    """The monitors of the fields in the region: E, and with permittivity tensors or conductors that
    cut through cells H, with the cells around."""
    out = [pullback.cells_monitor(grid, cells, freqs, E_NAMES, REGION)]
    if magnetic:
        out.append(pullback.cells_monitor(grid, pullback.with_margin(grid, cells, 2), freqs,
                                          pullback.H_NAMES, REGION + " H"))
    return out


def _add(parts: dict, sim, grid, cells, freqs, data, blocks: list, run, ports) -> None:
    """Run the currents of the ``blocks`` of slopes and add what they and the fields in the ``data``
    of the run ahead give to ``parts`` (:class:`Sensitivity`)."""
    from openem import rf

    dt, shape = float(sim.dt), next(iter(parts.values())).shape[:3]
    tensor, cut = ("Dx", "Dx") in parts, "Hx" in parts

    def fields(of) -> dict:
        magnetic = pullback.cells_field(of[REGION + " H"], grid, cells) if cut else {}
        return {**pullback.cells_field(of[REGION], grid, cells), **magnetic}

    ahead = fields(data)
    blocks = [b for b in map(_trimmed, blocks) if b is not None]
    layers = _layers(sim, grid, [cells, *(
        tuple((lo, lo + n) for lo, n in zip(b.start, b.values.shape)) for b in blocks)])
    used = np.flatnonzero([any(np.any(b.values[..., b.freqs == f]) for b in blocks) for f in freqs])
    back = _backwards(sim if ports is None else rf.attach(sim, ports.ports))
    for group, width in _groups(freqs[used], float(sim.run_time)) if used.size else []:
        at = used[group]
        longer = back.updated_copy(run_time=float(sim.run_time) + 10.0 / (2.0 * np.pi * width))
        pulses, mixing, unit = _pulses(freqs[at], width, dt, longer.num_time_steps)
        volumes = [_volumes(grid, layers, dt, float(f)) for f in freqs[at]]
        strengths = []
        for b in blocks:
            wanted = np.zeros((*b.values.shape[:3], at.size), dtype=np.complex128)
            for m, f in enumerate(freqs[at]):
                for k in np.flatnonzero(b.freqs == f):
                    # what is driven at a sample of H enters the reciprocity theorem with a minus
                    wanted[..., m] += (1.0 if b.name[0] == "E" else -1.0) * np.conj(
                        b.values[..., k]) / (_volume(volumes[m][b.name], b.start, wanted.shape) / UM ** 3)
            strengths.append(wanted @ mixing)
        # an objective may be of any size, the fields of a run in single precision may not
        size = max(float(np.abs(x).max()) for x in strengths)
        sources = [_source(grid, b, x[..., m] / size, pulse) for b, x in zip(blocks, strengths)
                   for m, pulse in enumerate(pulses) if np.any(x[..., m] != 0.0)]
        got = run(longer.updated_copy(sources=tuple(sources), normalize_index=0, monitors=tuple(
            _recorded(grid, cells, freqs[at], tensor or cut))))
        behind = fields(got)
        for m, k in enumerate(at):
            speed = 2.0 / dt * np.sin(np.pi * freqs[k] * dt)
            # E in V/um, the volume in m^3, the currents for 1 A um
            scale = -1j * speed * EPSILON_0 * 1e12 * size * unit[m]
            volume = {name: _volume(volumes[m][name], [c[0] for c in cells], shape) for name in ahead}
            for name in ahead:
                # H in A/um; it enters the reciprocity theorem with a minus
                of = 1.0 if name[0] == "E" else -MU_0 / EPSILON_0
                parts[name][..., k] += (of * scale * volume[name]
                                        * ahead[name][..., k] * behind[name][..., m])
            if not tensor:
                continue
            one, two = (pullback.displacement(simulation, grid, result[REGION + " H"], cells, index,
                                              volumes[m], speed)
                        for simulation, result, index in ((sim, data, k), (longer, got, m)))
            for a, b in ((a, b) for a in pullback.D_NAMES for b in pullback.D_NAMES):
                parts[a, b][..., k] -= scale * volume["E" + a[1]] * one[a, b] * two[a, a]
    if tensor:
        # there the curl of H is not that of D alone
        driven = [*pullback.cells_of_sources(sim, grid), *(
            tuple((lo, lo + n) for lo, n in zip(b.start, b.values.shape)) for b in blocks)]
        for a, b in ((a, b) for a in pullback.D_NAMES for b in pullback.D_NAMES):
            for block in driven:
                parts[a, b][tuple(slice(max(lo - 1 - first, 0), max(hi + 1 - first, 0))
                                  for (lo, hi), (first, _) in zip(block, cells))] = np.nan


def _seen(freqs: np.ndarray, dt: float) -> np.ndarray:
    """The frequencies at which the time stepping, which takes the mean of two steps for whatever
    is not a derivative, sees a medium that depends on the frequency."""
    return np.tan(np.pi * freqs * dt) / (np.pi * dt)


def _run(sim):
    from openem.nb import backend
    from openem.scene import media

    # Not backend.run: after a run that diverges it tries others, with another time step or other
    # media, and returns zeros in the end. The two runs of a gradient have to be of one simulation.
    # A folder per process: two that run at the same time must not share their files.
    try:
        with media.cloud_emulation():
            return backend._openem_run_inner(sim, task_name=f"gradient-{os.getpid()}", verbose=False)
    except backend.DivergenceError as error:
        raise RuntimeError(
            "a run for the gradient diverged. Something that rings for long can grow in a perfectly "
            "matched layer: shorten run_time, or use StablePML or Absorber boundaries") from error


# ----------------------------------------------------------------------------- parameters


def _permittivity(sim, freqs) -> dict:
    """``{(component, frequency): array}``: the relative permittivity with which the time stepping
    of a simulation answers at a frequency, once where nothing depends on the frequency. For cells
    with a tensor it is the inverse of the tensor, under pairs of components.

    With perfect conductors in the conformal treatment (:mod:`openem.scene.conformal`) it is the
    inverse everywhere: an edge of which the part ``l`` is outside answers with ``l`` times the inverse
    permittivity, which goes to zero evenly as the conductor takes the edge. The part of a face that
    is outside acts as its permeability and is given under ``Hx``, ``Hy`` and ``Hz``.

    With losses and poles it is taken from the coefficients of the update itself. In a cell with
    several dispersive media these come from a fit, which the mean of the permittivities differs
    from by percents."""
    from openem.scene import boundaries, build, conformal, media

    if media.is_freq_independent(sim) and not conformal.wanted(sim):
        plain = media.pec_free_sim(sim) if media.has_pec(sim) else sim
        same = {name: media.epsilon_complex(plain, name, float(freqs[0])) for name in E_NAMES}
        return {(name, f): same[name] for name in E_NAMES for f in freqs}
    grid = boundaries.build_grid(sim)
    with conformal.exact():
        made = build._materials(sim, grid)
    return {(what, f): eps for f in freqs
            for what, eps in _answer(made, grid.shape, float(sim.dt), float(f), conformal.wanted(sim)
                                     ).items()}


def _answer(made, shape: tuple, dt: float, freq: float, cut: bool) -> dict:
    """The permittivities that the update with the coefficients ``made``
    (:class:`openem.scene.build.Materials`) has for fields that go as ``exp(-2 pi i freq t)``, per
    component, and the entries of the inverse tensors per pair of them; ``cut`` for the conformal
    treatment, see :func:`_permittivity`.

    A pole steps as ``P' = A P + B (E' + E)``, so that ``P = B (z + 1) / (z - A) E`` with the factor
    ``z`` of one step; the conductivity acts on the mean of two steps as well."""
    from openem.scene._util import E_KEYS

    turn = np.exp(-2j * np.pi * freq * dt)

    def poles(am1, b, first, count):
        """The sums over the poles of each entry, of which the real parts act."""
        each = 0.5 * (turn + 1.0) * (b / (turn - 1.0 - am1) + b.conj() / (turn - 1.0 - am1.conj()))
        whose = np.repeat(np.arange(count), np.diff(first))
        return np.bincount(whose, each.real, count) + 1j * np.bincount(whose, each.imag, count)

    out = []
    for name in E_KEYS:
        eps = np.array(made.eps[name], dtype=np.complex128)
        if made.sigma[name] is not None:
            eps += made.sigma[name] * dt / (2.0 * EPSILON_0) * (turn + 1.0) / (turn - 1.0)
        out.append(eps)
    if made.disp is not None and made.disp.n_entry:
        d = made.disp
        answer = 2.0 * poles(d.am1, d.b, d.pole_ofs, d.n_entry)
        for c, eps in enumerate(out):
            part = np.ones(eps.size)        # of an edge outside conductors: the poles see the stored field
            if cut and made.conformal is not None:
                edges = made.conformal.edge_comp == c
                part[made.conformal.edge_cell[edges]] = made.conformal.edge_part[edges]
            cells = d.cell[d.comp == c]
            eps.reshape(-1)[cells] += answer[d.comp == c] * part[cells]
    if made.disp_mix is not None and made.disp_mix.n_entry:
        d = made.disp_mix
        along = d.eps_inf + 2.0 * poles(d.pa, d.pb, d.p_ofs, d.n_entry)
        across = d.zeta_inf + poles(d.qa, d.qb, d.q_ofs, d.n_entry)
        answer = (1.0 - d.beta) * along + d.beta / across
        for c, eps in enumerate(out):
            eps.reshape(-1)[d.cell[d.comp == c]] = answer[d.comp == c]
    found = dict(zip(E_NAMES, out))
    if cut:
        d = made.conformal
        for c, (name, key) in enumerate(zip(E_NAMES, E_KEYS)):
            found[name] = 1.0 / out[c]
            found[name].reshape(-1)[made.pec[key]] = 0.0
            # a face with its four edges in the conductor has no part outside, and no H
            held = [np.zeros(shape, dtype=bool) for _ in range(3)]
            for of, mask in enumerate(held):
                mask.reshape(-1)[made.pec[E_KEYS[of]]] = True
            u, v = (c + 1) % 3, (c + 2) % 3
            inside = held[u] & np.roll(held[u], -1, v) & held[v] & np.roll(held[v], -1, u)
            found[pullback.H_NAMES[c]] = np.where(inside, np.nan, 1.0)
            if d is not None:
                edges, faces = d.edge_comp == c, d.face_comp == c
                found[name].reshape(-1)[d.edge_cell[edges]] *= d.edge_part[edges]
                found[pullback.H_NAMES[c]].reshape(-1)[d.face_cell[faces]] = d.face_part[faces]
    if made.tensor is not None and made.tensor.n_entry:
        # the update of these cells takes the inverse of the tensor
        d, true = made.tensor, made.tensor.coupled_mask()
        inverse = np.linalg.inv(d.eps + d.sigma * dt / (2.0 * EPSILON_0) * (turn + 1.0) / (turn - 1.0))
        for a, first in enumerate(pullback.D_NAMES):
            mine = true & (d.comp == a)
            found[E_NAMES[a]].reshape(-1)[d.cell[mine]] = 0.0
            for b, second in enumerate(pullback.D_NAMES):
                found[first, second] = np.zeros(shape, dtype=np.complex128)
                found[first, second].reshape(-1)[d.cell[mine]] = inverse[mine, a, b]
    return found


def _tensor_shapes(sim) -> list:
    return [st.geometry for st in sim.structures if type(st.medium).__name__ == "FullyAnisotropicMedium"]


def _gyration(sim) -> np.ndarray:
    """What of the conductivity tensors turns the polarization without taking power."""
    tensors = [np.asarray(m.conductivity) for m in (sim.medium, *(st.medium for st in sim.structures))
               if type(m).__name__ == "FullyAnisotropicMedium"]
    return np.array([(sigma - sigma.T) / 2 for sigma in tensors])


def _conductors(sim) -> list:
    from openem.scene.poles import is_pec_like

    return [st for st in sim.structures if is_pec_like(st.medium)]


def _magnetic_conductors(sim) -> list:
    return [st.geometry for st in sim.structures if type(st.medium).__name__ == "PMCMedium"]


def _sampled_shapes(sim) -> list:
    """The shapes whose part of a cell is counted by sample points (:mod:`openem.mixing`)."""
    from openem import mixing
    from openem.scene.geometry import shapes_of
    from openem.scene.mirror import _elements

    return [g for st in sim.structures for g in _elements(st.geometry)
            if any(isinstance(shape, mixing.Sampled) for shape in shapes_of(g))]


def _refuse_moved_conductors(sim, other, index) -> None:
    """A staircase of conducting cells jumps from cell to cell; only the conformal treatment of
    perfect conductors with a volume follows a surface continuously."""
    from openem.scene import conformal, media

    before, after = _conductors(sim), _conductors(other)
    if len(before) != len(after):
        raise NotImplementedError(f"the number of perfect conductors changes with parameter {index}")
    changed = [b for a, b in zip(before, after) if a != b]
    solid = all(np.all(np.subtract(st.geometry.bounds[1], st.geometry.bounds[0]) > 0.0) for st in changed)
    if any(media.is_lossy_metal(st.medium) for st in changed):
        raise NotImplementedError(
            f"a conductor with a loss changes with parameter {index}, and what its loss changes by is not "
            "worked out: there is a derivative only for perfect conductors (PECMedium)")
    if not conformal.wanted(sim) or not solid:
        raise NotImplementedError(
            f"a perfect conductor changes with parameter {index}, and its cells jump from one to the "
            "next: there is a derivative only for conductors with a volume in the conformal treatment, "
            "Simulation(..., attrs={'openem': {'conformal': True}})")


def value_and_gradient(design, params, objective, *, step=STEP, ports=None, far_fields=(), slopes=None,
                       run=None):
    """The objective and its derivatives with respect to the parameters of a design.

    Args:
        design: a function that takes the parameters, an array, and returns an
            :class:`openem.em.Simulation`. What changes with them is the shapes and the media;
            the domain, the sources and the monitors stay, and the grid is kept as it is for
            ``params``.
        params: the parameters, in any units.
        objective: a function that takes the data of the run and returns a real number, as for
            :func:`sensitivity`.
        step: by how much each parameter is changed to see how the permittivities follow, one
            number or one per parameter. The default gives the slope at the point itself. On a
            coarse grid the result ripples as a face moves through a cell, and the slope at a
            point can then point away from the trend; a step of up to one cell takes the mean
            slope of the permittivity over that distance instead. For the gap in
            ``examples/04_gradient.py`` (cells of 25 nm) the slope at the point is -0.11 per um and
            the trend over a cell to either side 0.64; with a step of one cell the gradient is
            0.59.
        ports, far_fields, slopes: as for :func:`sensitivity`.
        run: what runs a simulation, by default :func:`openem.run`.

    Returns:
        ``(value, gradient)``, the gradient with the shape of ``params``.
    """
    from openem.scene import conformal, mirror

    params = np.array(params, dtype=np.float64)
    steps = np.broadcast_to(np.asarray(step, dtype=np.float64), params.shape)
    drawn = design(params.copy())
    pinned = pinned_grid(drawn)
    drawn = drawn.updated_copy(grid_spec=pinned)
    sim = mirror.complete(drawn)
    freqs = _frequencies(sim, ports)
    here = _permittivity(sim, freqs) if conformal.wanted(sim) else {}

    changes = []                                 # per parameter {(component, f): (cells, slope)}
    lo, hi = np.array(sim.grid.num_cells), np.zeros(3, dtype=int)
    for index in np.ndindex(params.shape):
        ends = []
        for sign in (1.0, -1.0):
            moved = params.copy()
            moved[index] += sign * steps[index]
            other = mirror.complete(design(moved).updated_copy(grid_spec=pinned))
            for what in ("size", "center", "sources", "monitors", "boundary_spec", "symmetry"):
                if getattr(other, what) != getattr(sim, what):
                    raise NotImplementedError(f"the {what} of the simulation changes with parameter "
                                              f"{index}: only shapes and media may")
            if _tensor_shapes(other) != _tensor_shapes(sim):
                raise NotImplementedError(f"the shape of a structure with a permittivity tensor changes "
                                          f"with parameter {index}: such a medium has no averaging at "
                                          "its surface, so that the result jumps from cell to cell")
            if not np.array_equal(_gyration(other), _gyration(sim)):
                raise NotImplementedError(f"the antisymmetric part of a conductivity tensor changes with "
                                          f"parameter {index}: its derivative would be off by some ten "
                                          "percent. Use the difference of two runs")
            if _magnetic_conductors(other) != _magnetic_conductors(sim):
                raise NotImplementedError(f"a perfect magnetic conductor changes with parameter {index}: "
                                          "its cells jump from one to the next, and there is no derivative")
            if steps[index] == STEP and _sampled_shapes(other) != _sampled_shapes(sim):
                raise NotImplementedError(
                    f"a clipped, transformed or meshed shape changes with parameter {index}, or one that "
                    "crosses a plane of symmetry without being symmetric. Its part of a cell is counted by "
                    "points, which gives no slope at a point: give the step, one that moves it by about a "
                    "cell")
            moving = _conductors(other) != _conductors(sim)
            if moving:
                _refuse_moved_conductors(sim, other, index)
            ends.append(_permittivity(other, freqs))
        follows = {}
        for key, plus in ends[0].items():
            slope = (plus - ends[1][key]) / (2.0 * steps[index])
            if here and key[0] in E_NAMES:       # of the inverse; E is zero where that is zero
                slope = np.divide(-slope, here[key] ** 2, out=np.zeros_like(slope), where=here[key] != 0.0)
            elif here:
                slope = np.where(np.isnan(slope + here[key]), 0.0, slope)
            where = np.nonzero(slope)
            follows[key] = (where, slope[where])
            for a, i in enumerate(where):
                if i.size:
                    lo[a], hi[a] = min(lo[a], i.min()), max(hi[a], i.max() + 1)
        if moving and not any(where[0].size for where, _ in follows.values()):
            raise NotImplementedError(f"parameter {index} changes a conductor that is thinner than a cell: "
                                      "the grid does not follow it, and there is no derivative")
        changes.append(follows)

    if np.any(hi <= lo):                         # nothing in the grid follows the parameters
        lo = np.array(sim.grid.num_cells) // 2
        hi = lo + 1
    cells = tuple((int(a), int(b)) for a, b in zip(lo, hi))
    found = sensitivity(sim, objective, cells, ports=ports, far_fields=far_fields, slopes=slopes, run=run)
    gradient = np.zeros(params.shape)
    for index, follows in zip(np.ndindex(params.shape), changes):
        for (what, freq), (where, slope) in follows.items():
            inside = tuple(i - a for i, a in zip(where, lo))
            weights = found.parts[what][(*inside, int(np.flatnonzero(freqs == freq)[0]))]
            gradient[index] += float(np.sum(weights * slope).real)
    if np.any(np.isnan(gradient)):
        raise NotImplementedError("a source, or a monitor that the objective reads, lies in or beside a "
                                  "medium with a permittivity tensor that changes: move it away, or keep "
                                  "that medium as it is")
    return found.value, gradient
