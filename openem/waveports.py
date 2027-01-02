# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Wave ports: a structure is fed through the cross-section of a waveguide or a cable.

    from openem import rf

    port = rf.WavePort(name="in", center=(0, 0, -20000), size=(22860, 10160, 0), direction="+")
    data = rf.solve(sim, [port, other], freqs)
    s21 = data.s_param("out", "in")

A wave port is a plane across a guide that carries one of its modes: a hollow guide, a coaxial
line, a strip with its ground. The mode is that of the grid (:mod:`openem.scene.guided`), with
the conductors and the walls of the domain as the solver sees them, so nothing has to be said
about it. A mode source a few cells behind the plane sends the mode in; what passes the plane
in either direction is read there by a mode monitor; the S-parameters are ratios of these
amplitudes. They refer to the mode of each port, whatever its impedance is.

**The guide goes on behind the port** into the absorber of the domain, which takes what comes
back: the plane has to lie :data:`ROOM` cells or more inside the domain. What the absorber does
reflect, a part in a thousand or so, is taken out when every port is driven
(:func:`openem.rf.collect`).

**On an open line**, a strip over its ground or between two sheets, the field reaches the rim of the window,
and the walls that the mode has there are not in the structure. The currents of the source run on along the
rim to the conductors that cross it (:func:`openem.scene.guided.with_closed_rim`): if they ended there, they
would leave charges, whose field is read as a reflection that grows as 1 / f and with shorter cells along the
line. A straight strip of 3 mm on a board of 1.5 mm, in a window of 9 by 5 mm, then sends back up to 0.27 from
1 to 10 GHz, and 0.003 as it is. The port still refers to the line between the walls of its window: its
impedance is that of this line, and behind the port the field turns into that of the open one. So S21 of the
straight line is 1 % low, 0.5 % in a window of 15 by 8 mm and 0.2 % in one of 24 by 12, though all the power
arrives. In a closed guide or cable nothing reaches the rim.

**A guide rings on at its cut-off**, where a wave hardly moves along it: what the pulse has left there stays
for long, the longer the guide the longer. Sums that stop with the run spread it over the whole band: a
straight guide of 100 mm passes 0.963 of the power at 1.02 times its cut-off after 20 ns, and a finer grid
does not help. What follows after the end is known, though: it falls as a power of time at a frequency that
the mode of the guide gives (:func:`cutoffs`), and :mod:`openem.cutoff` adds it. Something else can ring at
the frequencies next to the band. So every port is read by three sums, one to the end and two that fade out
before it, and :func:`settled` takes at each frequency the one that has come to rest and says how far off it
may be.
Of a resonance in the band that has not rung down the sum to the end has more, and is taken. All this comes
from a record of the waves in time, so it starts where the run has ended, at its ``shutoff`` too.

**A closed port stands inside the domain**, as at the foot of a horn in open space: the guide ends there
on a metal plate. The cell in front of the plate lets the mode out as if the guide went on
(:class:`openem.em.InternalAbsorber`), the source stands a few cells further in and the waves are read
:data:`CLOSED_AT` cells from the plate, so that far the guide has to keep its cross-section. The phase of
the S-parameters is moved back to the plane of the port. Where the guide changes further on (a horn), fields
below cut-off could draw power from that cell, so it then has no field along the guide
(:mod:`openem.scene.oneway`). A mode with a field of its own along the guide, a TM mode, cannot do without:
give it a guide that runs straight over a few of its widths.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from openem import cutoff
from openem import ports as _core
from openem.cpml import C_0
from openem.units import UM

#: The objects that stand for wave ports carry names that start with this.
NAME_PREFIX = "__openem_waveport_"
#: Cells from the plane of a port to the source behind it, and to the end of the domain.
SOURCE_BEHIND = 3
ROOM = 5
#: Cells from the plate of a closed port to its absorbing plane, its source and the plane that is read.
CLOSED_ABSORBER, CLOSED_SOURCE, CLOSED_AT = 1, 3, 6
#: The mode of a closed port is let out over the band where that is wider than this part of its middle.
CLOSED_BAND = 0.02
#: Above this number of frequencies the modes are solved at ``SOLVED_AT`` of them and interpolated, or at more
#: where these do not tell the index in between (:func:`openem.scene.guided.over_frequencies`).
SOLVED_AT = 11
#: Frequencies at which the source has the profile of the mode.
SOURCE_FREQS = 3
#: The record of the waves has at least this many samples in a period of the highest frequency.
SAMPLES = 12
#: Cut-offs that are this part of a turn apart by the end of the run are one.
SAME_STOP = 0.05
#: The logarithm by which the power that a recorded mode stands for may differ between two frequencies.
SAME_MODE = 0.5
#: How fast the value over frequency turns from one sum to the other where they are equally good
#: (:func:`settled`). The smallest power with which none of twelve runs, of filters, a horn and an oven, is
#: farther from a longer one than with the better sum at each frequency (root of the mean square over
#: frequency): with 2 nine of them are, by up to 16 %, with 4 two, by 2 %.
TURN = 6


@dataclass(frozen=True)
class WavePort:
    """A port on the cross-section of a guide.

    Attributes:
        name: Name of the port.
        center: Centre of the plane, in um.
        size: Size of the plane, in um; 0 along the guide. It has to hold the whole mode: a closed
            guide to its walls, an open one (a microstrip line) with a few times its height around.
        direction: ``"+"`` or ``"-"``, the direction along the guide that leads into the structure.
        mode_index: Which mode of the guide, counted from 0 in the order of falling effective index, from the
            highest refractive index of the transparent materials downwards.
        near_index: Instead of that number: the mode whose effective index lies closest to this one, at each
            frequency. For a wave bound to the surface of a metal, whose index lies above those of the
            materials around it, where counting does not look.
        impedance: The number a Touchstone file gives for the port, in ohms. The S-parameters do
            not depend on it: they refer to the mode of the guide.
        closed: Whether the guide ends at the port, on a metal plate, and not in the absorber of the domain.
        polarization: For a guide with two modes of the same index, as a round one has them: the
            direction of the mean electric field of the mode of this port, in degrees from the first of
            the two axes of the plane (in the order x, y, z) towards the second. ``mode_index`` is then the
            number of the first mode of the pair. Two ports on the same plane, a quarter turn apart, take
            the whole pair; driven together with the same amplitude and a quarter of a period apart
            (:func:`openem.rf.solve`), they send in a wave that turns.
    """

    name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    direction: str = "+"
    mode_index: int = 0
    impedance: float = 50.0
    closed: bool = False
    near_index: float | None = None
    polarization: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "center", tuple(float(v) for v in self.center))
        object.__setattr__(self, "size", tuple(float(v) for v in self.size))
        if len(self.center) != 3 or len(self.size) != 3:
            raise ValueError(f"port '{self.name}': center and size have three numbers each")
        if sorted(v > 0 for v in self.size) != [False, True, True] or min(self.size) < 0:
            raise ValueError(f"port '{self.name}': a wave port is a plane, with one size 0 (along the "
                             f"guide) and two greater than 0, got {self.size}")
        if self.direction not in ("+", "-"):
            raise ValueError(f"port '{self.name}': direction is '+' or '-', got {self.direction!r}")
        if self.closed and self.polarization is not None:
            raise ValueError(f"port '{self.name}': the plate of a closed port lets out one mode and sends the "
                             "other one of a pair back, so a closed port has no polarization")
        if int(self.mode_index) != self.mode_index or self.mode_index < 0:
            raise ValueError(f"port '{self.name}': mode_index counts from 0, got {self.mode_index}")
        if self.near_index is not None and (self.mode_index or not 0 < self.near_index < np.inf):
            raise ValueError(f"port '{self.name}': near_index is a number above 0 that takes the place of "
                             f"mode_index, got {self.near_index} and mode {self.mode_index}")
        if not self.impedance > 0:
            raise ValueError(f"port '{self.name}': the impedance must be positive")
        if self.polarization is not None:
            object.__setattr__(self, "polarization", float(self.polarization))
            if not np.isfinite(self.polarization):
                raise ValueError(f"port '{self.name}': the polarization is an angle in degrees")
            if self.near_index is not None:
                raise ValueError(f"port '{self.name}': a pair of modes is given by the number of its first one "
                                 "(mode_index), not by an index that it lies near (near_index)")

    @property
    def axis(self) -> int:
        """The axis along the guide."""
        return self.size.index(0.0)

    def as_dict(self) -> dict:
        return asdict(self)

    def mode_spec(self, lib, **more):
        """What finds the mode of the port, as number ``mode_index`` of those it asks for."""
        first = int(self.mode_index)
        if self.near_index is not None:
            more["target_neff"] = float(self.near_index)
        if self.polarization is None:
            return lib.ModeSpec(num_modes=first + 1, **more)
        return lib.ModeSpec(num_modes=first + 2, turned_pair=(first, float(np.radians(self.polarization))),
                            **more)


def source_name(port_name: str) -> str:
    return f"{NAME_PREFIX}{port_name}_mode_source"


def monitor_name(port_name: str) -> str:
    return f"{NAME_PREFIX}{port_name}_modes"


def power_name(port_name: str) -> str:
    return f"{NAME_PREFIX}{port_name}_power"


def record_name(port_name: str) -> str:
    return f"{NAME_PREFIX}{port_name}_record"


def _lines(sim, axis: int) -> tuple[np.ndarray, float]:
    """The grid lines along ``axis`` inside the domain, without those of an absorber, in um, and a
    length far below a cell."""
    lines = np.asarray(getattr(sim.grid.boundaries, "xyz"[axis]), dtype=np.float64)
    tol = 1e-6 * float(np.min(np.diff(lines)))
    lo, hi = (float(edge[axis]) for edge in sim.bounds)
    return lines[(lines > lo - tol) & (lines < hi + tol)], tol


def _inner(sim, port: WavePort) -> tuple[tuple, tuple]:
    """Centre and size of the part of the plane that leaves out the samples on its edges: the power
    through it can be read where the plane ends on the walls of the domain too."""
    center, size = list(port.center), list(port.size)
    for d in range(3):
        if d == port.axis:
            continue
        lines, tol = _lines(sim, d)
        within = lines[np.abs(lines - port.center[d]) < port.size[d] / 2 + tol]
        if within.size > 2:                       # a sample stands for what is nearer to it than to others
            low = within[1] - 0.25 * (within[1] - within[0])
            high = within[-2] + 0.25 * (within[-1] - within[-2])
            center[d], size[d] = (low + high) / 2, high - low
    return tuple(float(v) for v in center), tuple(float(v) for v in size)


def _in_front(sim, port: WavePort, cells: int) -> float:
    """The grid line so many cells in front of the plate of a closed port, in um."""
    lines, tol = _lines(sim, port.axis)
    at = port.center[port.axis]
    ahead = lines[lines > at + tol] if port.direction == "+" else lines[lines < at - tol][::-1]
    if ahead.size <= CLOSED_AT:
        raise ValueError(f"port '{port.name}': a closed port needs more than {CLOSED_AT} cells of its guide "
                         f"before it, and the domain has {ahead.size} from {'xyz'[port.axis]} = {at:g} um")
    return float(ahead[cells - 1])


def _moved(port: WavePort, at: float) -> tuple:
    """The centre of the plane of ``port`` with another place along the guide."""
    return tuple(at if d == port.axis else v for d, v in enumerate(port.center))


def read_at(sim, port: WavePort) -> tuple:
    """The centre of the plane on which the waves of ``port`` are read, in um."""
    return _moved(port, _in_front(sim, port, CLOSED_AT)) if port.closed else port.center


def absorbers(sim, port: WavePort, freqs, lib) -> list:
    """The plane that lets the mode out of the closed end of a port; nothing where the guide goes on."""
    if not port.closed:
        return []
    low, high = float(np.min(freqs)), float(np.max(freqs))
    wide = high - low > CLOSED_BAND * 0.5 * (low + high)
    place = {"center": _moved(port, _in_front(sim, port, CLOSED_ABSORBER)), "size": port.size}
    edge = lib.ModeABCBoundary(
        plane=lib.Box(center=read_at(sim, port), size=port.size), mode_index=int(port.mode_index),
        mode_spec=port.mode_spec(lib),
        freq_spec=lib.BroadbandModeABCSpec(frequency_range=(low, high)) if wide else 0.5 * (low + high))
    back = "-" if port.direction == "+" else "+"
    return [lib.InternalAbsorber(direction=back, boundary_spec=edge, **place)]


def modes_at(sim, port: WavePort, freqs, spec) -> tuple:
    """``(cross-section, modes at each frequency)`` of the guide of a port in a simulation of
    :mod:`openem.em`, as ``spec`` (a ``ModeSpec``) asks for them."""
    from openem import em
    from openem.scene import boundaries, guided

    this = guided.cut(sim, boundaries.build_grid(sim), em.Box(center=read_at(sim, port), size=port.size))
    return this, [guided.solve(this, spec, float(f)) for f in freqs]


def _behind(sim, port: WavePort) -> float:
    """Where the source of ``port`` lies along the guide, in um; refuses a port without room."""
    if port.closed:
        return _in_front(sim, port, CLOSED_SOURCE)
    lines, tol = _lines(sim, port.axis)
    at = port.center[port.axis]
    if port.direction == "+":
        outside = lines[lines < at - tol][::-1]
    else:
        outside = lines[lines > at + tol]
    if outside.size < ROOM:
        raise ValueError(
            f"port '{port.name}': its plane at {'xyz'[port.axis]} = {at:g} um has {outside.size} cells "
            f"of the domain behind it, and a wave port needs {ROOM}: the guide goes on behind the port "
            "and through the absorber at the end of the domain")
    return float(outside[SOURCE_BEHIND - 1])


def objects(sim, port: WavePort, freqs, source_time, lib, weak: bool = False) -> tuple[list, list]:
    """``(sources, monitors)`` of one port; no source where ``source_time`` is None.

    The amplitudes of its mode are recorded over time as well. Where the pulse is ``weak`` in the band,
    :func:`rest` takes the record, of every step and of the mode at the frequency of the pulse. Elsewhere it
    is for :func:`sums`, with the mode at the highest frequency and as few samples as its waves need."""
    from openem.scene.kinds import is_own

    read = {}
    if len(freqs) > SOLVED_AT:
        read["interp_spec"] = lib.ModeInterpSpec.cheb(SOLVED_AT)
    behind = _behind(sim, port)
    sources = []
    if source_time is not None:
        sources.append(lib.ModeSource(
            center=_moved(port, behind), size=port.size, direction=port.direction, source_time=source_time,
            mode_spec=port.mode_spec(lib), mode_index=int(port.mode_index), num_freqs=SOURCE_FREQS,
            name=source_name(port.name), **({"closed_rim": True} if is_own(sim) else {})))
    at = read_at(sim, port)
    inner = _inner(sim, replace(port, center=at))
    monitors = [
        lib.ModeMonitor(center=at, size=port.size, freqs=tuple(float(f) for f in freqs),
                        mode_spec=port.mode_spec(lib, **read), name=monitor_name(port.name)),
        lib.FluxTimeMonitor(center=inner[0], size=inner[1], interval=1,
                            name=power_name(port.name))]
    top = float(np.max(freqs))
    how = {"interval": 1} if weak else {
        "interval": max(1, int(1 / (SAMPLES * top * float(sim.dt)))), "freq_spec": top}
    monitors.append(lib.ModeTimeMonitor(center=at, size=port.size, mode_spec=port.mode_spec(lib),
                                        name=record_name(port.name), **how))
    return sources, monitors


def settled(sums: np.ndarray, size=1.0, after=(1.0, np.inf), least=0.0,
            early=None) -> tuple[np.ndarray, np.ndarray]:
    """``(early, error)`` over frequency, from a quantity ``(3, nf, ...)`` by three sums, the one to the end
    and the two that fade out (:func:`openem.cutoff.sums`): the share, from 0 to 1, that the one that fades
    early has in the best value (:func:`mixed`), and how far off that may be, as a part of ``size``.

    What is still missing at the end of a run changes a sum with the place where it stops. Where the sum to
    the end differs more from the late one than the late one from the early one, what the others take out is a
    field at other frequencies, and the early one is as good as the two agree. Where it differs less, the
    field was running down there, and the sum to the end is the best of the three. :func:`after` says what
    part of its last difference it may still miss, and how much at most; that is no less than ``least``. With
    the two differences ``a`` and ``b`` the share is ``a^n / (a^n + b^n)``, ``n`` being :data:`TURN`: one half
    where they are equal, so that the value does not jump from one sum to the other. ``early`` is the share
    where something else has given it."""
    last, between = (np.nanmax(np.abs(a - b).reshape(a.shape[0], -1), axis=1) / size
                     for a, b in zip(sums, sums[1:]))
    if early is None:
        most = np.maximum(last, between)
        a, b = (np.divide(d, most, out=np.zeros_like(d), where=most > 0) ** TURN for d in (last, between))
        early = np.divide(a, a + b, out=np.zeros_like(a), where=most > 0)
    missed = np.maximum(np.minimum(last * after[0], after[1]), least)
    return early, early * between + (1.0 - early) * missed


def mixed(sums: np.ndarray, early: np.ndarray) -> np.ndarray:
    """The best value of a quantity ``(3, nf, ...)`` by three sums, with the share ``early`` of
    :func:`settled`: ``(nf, ...)``."""
    return sums[0] + early.reshape(-1, *[1] * (sums.ndim - 2)) * (sums[2] - sums[0])


def after(sim_data, ports, stops) -> tuple[float, np.ndarray, float]:
    """``(part, most, left)``: what a run may have missed by its end, from the record of the waves at ports
    without what rings at the cut-offs ``stops``; that much of the largest wave at its end is ``left``.

    With the largest wave falling by ``q`` over the last fifth of the run, the time after has ``q / (1 - q)``
    times what that fifth had, and here no more than the same. The fall over the last tenth counts where it is
    the slower one: a short run has its pulse in the fifth. ``most``, over frequency, is that wave at the end
    for as long as it takes to fall by ``e``, over the largest sum of a wave at that frequency. The size of a
    wave is that of its envelope, from its value and its slope."""
    ends, seen, whole = np.zeros(3), 0.0, 0.0
    for p in ports:
        t, a, steps = _recorded(sim_data, p)
        freqs = np.asarray(sim_data[monitor_name(p.name)].amps.coords["f"].values, dtype=np.float64)
        seen = np.maximum(seen, np.max(np.abs(_core.transform(a * steps, t, freqs)), axis=0))
        whole = max(whole, np.max(np.abs(a[:, int(0.95 * t.size):])))
        a = a - cutoff.tail(a, t, t[-1], stops, [])[0]
        slope = np.gradient(a, t, axis=1) / (2 * np.pi * np.mean(freqs))
        size = np.max(np.hypot(np.abs(a), np.abs(slope)), axis=0)
        for i, last in enumerate((0.8, 0.9, 1.0)):
            ends[i] = max(ends[i], np.max(size[int((last - 0.05) * t.size):int(np.ceil(last * t.size))]))
    if not ends[2] > 0:
        return 0.0, np.zeros(np.shape(seen)), 0.0
    left = min(1.0, ends[2] / whole)
    q = max(ends[2] / ends[0], (ends[2] / ends[1]) ** 2)
    if not q < 1:
        return 1.0, np.full(np.shape(seen), np.inf), left
    return min(1.0, q / (1.0 - q)), ends[2] * 0.2 * t.size / np.log(1.0 / q) / seen, left


def waves(sim_data, port: WavePort) -> tuple[np.ndarray, np.ndarray]:
    """``(in, out)``: the amplitudes of the mode that enter the structure through ``port`` and leave
    it, over frequency, with ``|amplitude|^2`` in watts (those that the cells of the grid carry,
    :func:`openem.scene.guided.monitor_data`) and the time dependence ``exp(+j w t)``."""
    data = sim_data[monitor_name(port.name)]
    enter, leave = (np.conj(np.asarray(data.amps.sel(direction=d, mode_index=int(port.mode_index)).values,
                                       dtype=np.complex128)) for d in _ways(port))
    turn = _turn(data, port)
    return enter * turn, leave / turn


def _turn(data, port: WavePort) -> np.ndarray:
    """What takes the wave that enters from the plane on which ``port`` is read back to its own."""
    if not port.closed:
        return np.ones(data.amps.f.size)
    index = np.conj(np.asarray(data.n_complex.sel(mode_index=int(port.mode_index)).values))
    way = abs(data.monitor.center[port.axis] - port.center[port.axis]) * UM
    return np.exp(2j * np.pi * np.asarray(data.amps.f) / C_0 * index * way)


def line_impedance(sim_data, port: WavePort) -> np.ndarray | None:
    """The characteristic impedance of the line that ``port`` feeds over frequency, in ohm and with
    the time dependence ``exp(+j w t)``; None where its guide is a single conductor or none."""
    values = sim_data[monitor_name(port.name)].line_impedance
    if values is None:
        return None
    return np.conj(np.asarray(values.sel(mode_index=int(port.mode_index)).values, dtype=np.complex128))


def attenuation(sim_data, port: WavePort) -> np.ndarray | None:
    """The attenuation constant of the mode of a wave port over frequency, in 1/m. None where the walls of
    the guide change one cell behind the plane."""
    values = sim_data[monitor_name(port.name)].attenuation
    return None if values is None else np.asarray(values.sel(mode_index=port.mode_index))


def _ways(port: WavePort) -> tuple[str, str]:
    """The directions in which a wave enters the structure through the port and leaves it."""
    return port.direction, {"+": "-", "-": "+"}[port.direction]


def _recorded(sim_data, port: WavePort) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(t, (2, nt), (nt,))``: the waves that enter and leave in time, with the time dependence
    ``exp(+j w t)``, and the weights of the samples in an integral over the run.

    The weights are 1 but for the last two samples. The run goes on after the last one, for the steps that
    the record of the power has, of every step, and half a step more: over those the line through the two."""
    data = sim_data[record_name(port.name)]
    record = data.amps.sel(mode_index=int(port.mode_index))
    t = np.asarray(record.coords["t"].values, dtype=np.float64)
    a = np.stack([np.conj(record.sel(direction=d).values) for d in _ways(port)]).astype(np.complex128)
    each, weights = int(data.monitor.interval), np.ones(t.size)
    rest = (sim_data[power_name(port.name)].flux.size - 1 - (t.size - 1) * each + 0.5) / each
    weights[-2:] += -rest ** 2 / 2, rest ** 2 / 2 + rest - 0.5
    return t, a, weights


def cutoffs(sim_data, ports) -> list:
    """The cut-offs in Hz of the modes of ``ports``, in the band or up to an octave below it, each once.

    Over the square of the frequency, that of ``n_eff f`` is a straight line in a hollow guide, and in any
    guide close to its cut-off, where it crosses zero. Two modes close above it say where. A wave in the run
    has the frequency ``f`` whose ``sin(pi f dt) / (pi dt)`` is that. Losses give it a negative imaginary
    part."""
    from openem import em

    sim, found = sim_data.simulation, []
    dt = float(sim.dt)

    def crossing(f, n):
        x, y = f ** 2, (n * f) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.sqrt(x[0] - y[0] * (x[1] - x[0]) / (y[1] - y[0]))

    end = float(sim_data[power_name(ports[0].name)].flux.coords["t"].values[-1])
    for port in ports:
        index = sim_data[monitor_name(port.name)].n_complex.sel(mode_index=int(port.mode_index))
        f = np.asarray(index.coords["f"].values, dtype=np.float64)
        ends = [int(np.argmin(f)), int(np.argmax(f))]
        about = crossing(f[ends], np.asarray(index.values, dtype=np.complex128)[ends]).real
        if not 0.5 * f.min() < about < f.max():
            continue                                          # a line, or one frequency
        near = about * np.array([1.02, 1.05])
        modes = modes_at(sim, port, near, port.mode_spec(em))[1]
        index = np.array([m.n_eff[int(port.mode_index)] for m in modes], dtype=np.complex128)
        stop = complex(np.arcsin(np.pi * dt * crossing(near, index)) / (np.pi * dt))
        stop = complex(stop.real, min(stop.imag, 0.0))
        if all(abs(stop - other) * end > SAME_STOP for other in found):
            found.append(stop)
    return found


def sums(sim_data, port: WavePort, stops) -> np.ndarray:
    """``(3, 2, nf)``: the :func:`waves` of a port by the three sums of :func:`openem.cutoff.sums`, with the
    cut-offs ``stops`` of the structure.

    A frequency monitor adds up to the end. What the others leave out, and what rings on at a cut-off after
    the run, comes from the record of the waves in time. That belongs to the mode at one frequency, whose E
    and H carry the same power in another proportion than those at the others, so the part that goes with E
    and the one that goes with H are each put on the scale of the monitor by what the two have to the end.
    Where the recorded mode is another one than that of the monitor, as their order can change with the
    frequency, all three are the first."""
    data = sim_data[monitor_name(port.name)]
    freqs = np.asarray(data.amps.coords["f"].values, dtype=np.float64)
    whole, turn = np.stack(waves(sim_data, port)), _turn(data, port)
    there = np.stack([turn, 1 / turn])
    t, a, steps = _recorded(sim_data, port)
    end = t[-1] + (steps[-2:].sum() - 1.5) * (t[1] - t[0])
    sides = np.array([[1, 1], [1, -1]])                       # with E, with H
    seen, both = sides @ _core.transform(a * steps, t, freqs), sides @ (whole / there)
    pulse = _core.transform(np.real(sim_data.simulation.sources[0].source_time.amp_time(t)), t, freqs)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = both / seen
        power = np.abs(scale[0] * scale[1] * pulse ** 2)
        same = np.isfinite(power) & (np.abs(np.log(power / np.nanmedian(power))) < SAME_MODE)
    scale = np.where(same, scale, 0.0)
    found = []
    for out, rest in cutoff.sums(a, t, end, stops, freqs):
        more = rest / (t[1] - t[0]) - _core.transform(out * steps, t, freqs)
        found.append(whole + sides @ (scale * (sides @ more)) / 2 * there)
    return np.stack(found)


def ringing(sim_data, ports, fwidth: float, part: float = 0.1, stretches: int = 5) -> tuple[float, float]:
    """How far the structure had rung down when the run ended: ``(tail, truncation)``, with the
    meaning they have in :class:`openem.rf.PortData`.

    The amplitude of the waves is taken from the power through the planes of ``ports``: its
    square root, the largest value in each of ``stretches`` parts of the end of the record. They
    follow a geometric series; what is left of it, over the area of the pulse, is the error
    that the missing part makes in an S-parameter.
    """
    tail = error = 0.0
    records = [sim_data[power_name(p.name)].flux for p in ports]
    peak = max(float(np.sqrt(np.max(np.abs(r.values)))) for r in records)
    if not peak > 0:
        return 0.0, 0.0
    area = peak / (np.sqrt(2.0 * np.pi) * fwidth)
    for r in records:
        a, t = np.sqrt(np.abs(np.asarray(r.values, dtype=np.float64))), np.asarray(r.coords["t"].values)
        tail = max(tail, float(np.max(a[-max(2, a.size // 50):])) / peak)
        ends = np.array_split(a[-max(stretches, int(part * a.size)):], stretches)
        tops = np.array([float(np.max(e)) for e in ends])
        if not tops[-1] > 0:
            continue
        q = min(0.95, (tops[-1] / tops[0]) ** (1.0 / (stretches - 1))) if tops[0] > 0 else 0.95
        error = max(error, tops[-1] * (t[-1] - t[0]) * part / stretches * q / (1.0 - q) / area)
    return tail, error


def rest(sim_data, ports, freqs, after: float, balanced: bool = False) -> np.ndarray:
    """What :func:`waves` of every port lacks because the run ended while they still rang, from the
    amplitudes over time (:func:`objects` with ``record``).

    :func:`ringing` cannot see it all: it takes the waves from the power through the planes, and the field of
    a charged conductor that discharges slowly carries none, yet at a frequency where the pulse has hardly
    anything it can be more than the pulse.

    Args:
        ports: The wave ports, all with a record.
        after: When the pulse is over, in seconds.
        balanced: Whether it has no part at 0 Hz.

    Returns:
        ``(3, 2, len(ports), nf)``, each time for the waves that enter and those that leave: what is to be
        added to them, and by how much two other fits differ from it (:func:`openem.ports.foretold`). Where
        the record is too short for a fit nothing is added, and the others are the most that its end lets
        expect.
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    dt, back = float(sim_data.simulation.dt), {"+": "-", "-": "+"}
    amps = [sim_data[record_name(p.name)].amps.sel(mode_index=int(p.mode_index)) for p in ports]
    t = np.asarray(amps[0].coords["t"].values, dtype=np.float64)
    v = np.stack([np.conj(np.asarray(a.sel(direction=d).values, dtype=np.complex128))
                  for a, p in zip(amps, ports) for d in (p.direction, back[p.direction])])
    v = v if v.imag.any() else v.real
    try:
        rate, size, offset, others = _core.foretold(v, t, dt, freqs, after, float(freqs.max()), balanced)
    except (ValueError, np.linalg.LinAlgError):
        rate, size, offset = np.zeros(0), np.zeros((0, len(v))), np.zeros((len(v), freqs.size))
        most = np.stack([_core.truncation_errors(x, t[:-1] + 0.5 * dt, freqs, np.ones((1, 1)), stretches=1)
                         for x in _core.half_step_average(v)])
        enters = (np.arange(len(v)) % 2 == 0)[:, None]
        others = np.stack([most * enters, most * ~enters])
    last = float(t[-1])
    whole = _core.sampled_average_transform(v, t, dt, freqs) + _core.rest(rate, size, last, dt, freqs)
    whole = whole / np.cos(np.pi * freqs * dt)
    # The monitor of the modes has E up to the step after the record and H up to half a step before that. In a
    # wave that enters H counts as E does, in one that leaves against it: half a step of their difference.
    lacks = _core.later(rate, size, last, dt, freqs, 2)
    end = (size.T @ np.exp(rate * dt))[:, None] * np.exp(-2j * np.pi * freqs * (last + dt))
    out = np.zeros((3, 2, len(ports), freqs.size), dtype=np.complex128)
    for k, port in enumerate(ports):
        pair = slice(2 * k, 2 * k + 2)
        lack = lacks[pair] + 0.25 * (end[pair] - end[pair][::-1])
        seen = whole[pair] - lack
        # from the mode of the record to that of the monitor at each frequency, by the larger of the two waves
        data = sim_data[monitor_name(port.name)]
        turn = np.stack([_turn(data, port), 1.0 / _turn(data, port)])
        larger = np.argmax(np.abs(seen), axis=0), np.arange(freqs.size)
        scale = (np.stack(waves(sim_data, port)) / turn)[larger] / seen[larger]
        out[0, :, k] = scale * (lack + offset[pair]) * turn
        out[1:, :, k] = scale * others[:, pair] * turn
    return out


__all__ = ["ROOM", "SOURCE_BEHIND", "WavePort", "absorbers", "after", "cutoffs", "monitor_name", "objects",
           "power_name", "read_at", "record_name", "rest", "ringing", "settled", "source_name", "sums",
           "waves"]
