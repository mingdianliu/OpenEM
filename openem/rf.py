# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Ports for a simulation: drive a structure through a feed and read S-parameters.

    import numpy as np
    import openem
    from openem import rf

    port = rf.LumpedPort(name="feed", center=(0, -4000, -397), size=(2460, 0, 794),
                         voltage_axis=2, impedance=50)
    data = rf.solve(sim, [port], freqs=np.linspace(4e9, 12e9, 161))
    s11 = data.s[:, 0, 0]              # reflection coefficient at the feed
    z_in = data.z_in("feed")           # input impedance in ohms
    fields = data.sim_data["feed"]     # the SimulationData of that run

``sim`` is a simulation without sources: the geometry, the boundaries and
whatever monitors are wanted (far-field projection, fields). The ports supply the excitation.
:func:`solve` runs the simulation once per driven port, with every other port terminated in its
own impedance. :func:`solve_together` runs it once with several ports driven at the same time,
each after a delay of its own if wanted: the elements of an antenna array, steered or not, or the
ends of the guides that meet in a junction. What a port sends back in such a run is its active
reflection coefficient (:class:`ActiveData`).

A port is a :class:`LumpedPort`, a source with a resistance in a small gap between two conductors,
or a :class:`WavePort`, the cross-section of a waveguide or a cable with one of its modes. One
simulation may have both.

How a lumped port is put on the grid, and how voltage and current follow from the field on its
cells, is described in :mod:`openem.ports`; wave ports in :mod:`openem.waveports`. This module only
adds the objects of the ports and turns what was recorded into S-parameters.

**Normalization.** Frequency-domain monitor data of a port run are normalized to a source of
1 V at every frequency, that is to an available power of ``1 / (8 R)`` watts at the driven port.
With several ports driven at the same time it is the source of the first of them, in the order
of the ports, that is 1 V. In a run driven through a wave port, or through several ports of which the
first is one, they belong to a source that sends in a wave of about 1 W: the power of what it did send
in is :meth:`PortData.power_available`, or :meth:`ActiveData.entering` squared.

**Convention.** S-parameters and impedances follow the engineering convention
``exp(+j 2 pi f t)`` (an inductor is ``+j w L``), the convention of Touchstone files. Field data
in the returned ``SimulationData`` keep Tidy3D's ``exp(-i w t)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from openem import cutoff
from openem import ports as _core
from openem import transient
from openem.network import renormalize
from openem.ports import LumpedPort  # noqa: F401  (part of this module's interface)
from openem.scene.kinds import is_own, library, name_of
from openem.scene.ports import seated
from openem.units import UM
from openem.waveform import share as pulse_share
from openem import waveports as _waves
from openem.waveports import WavePort

__all__ = ["ActiveData", "LumpedPort", "PortData", "WavePort", "attach", "collect", "collect_together",
           "default_source_time", "resonances", "solve", "solve_together", "with_voltages"]


#: With a wave port the edges of the band lie this many standard deviations from the middle of the
#: pulse's spectrum, and not one. Below its cutoff a guide carries nothing away: what the pulse has
#: there stays for long near the cutoff, and for ever in a part of the structure that resonates
#: below it, such as a dielectric in a hollow guide.
WAVE_PORT_EDGES = 2.0


def default_source_time(freqs, lib=None, ports=()):
    """A Gaussian pulse that covers ``freqs``: centred on the band, with the band edges at one
    standard deviation of its spectrum, at :data:`WAVE_PORT_EDGES` if there is a wave port among
    ``ports``. Where that is :data:`WEAK` somewhere in the band it starts earlier (:data:`EARLY`), and
    the carrier is at its largest in the middle. ``lib`` is the module whose ``GaussianPulse`` is made, by
    default :mod:`openem.em`. The functions of this module take either kind of pulse; a source of
    Tidy3D made by hand takes only its own: ``default_source_time(freqs, td)``."""
    if lib is None:
        from openem import em as lib

    f = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    lo, hi = float(f.min()), float(f.max())
    if not lo > 0:
        raise ValueError("frequencies must be positive")
    f0 = 0.5 * (lo + hi)
    edges = WAVE_PORT_EDGES if any(isinstance(p, WavePort) for p in ports) else 1.0
    fwidth = max(0.5 * (hi - lo), 0.1 * f0) / edges
    pulse = lib.GaussianPulse(freq0=f0, fwidth=fwidth)
    if not _weak(pulse, f):
        return pulse
    half_turn = np.pi * fwidth / f0                     # of the carrier, in the same unit as the offset
    return lib.GaussianPulse(freq0=f0, fwidth=fwidth, offset=float(half_turn * np.ceil(EARLY / half_turn)))


#: When the port voltages are recorded every few steps (:func:`record_interval`), the samples have
#: to resolve everything the pulse excites. The spectrum of a Gaussian pulse is counted up to
#: ``SPECTRUM_REACH`` standard deviations above its centre, where it has fallen to exp(-15) of
#: its peak, and there have to be ``SAMPLES_PER_PERIOD`` samples in a period of that frequency; the
#: sampling theorem asks for two. What lies above half the sampling rate folds back. Into a band up to one
#: deviation above the centre comes what lies 13 or more above it: exp(-84) of the peak, and from the step
#: with which a pulse begins ``offset`` deviations before its middle, whose spectrum falls as one over the
#: distance, ``exp(-offset^2 / 2) / (13 sqrt(2 pi))``, 1.1e-7 at the usual 5.
SPECTRUM_REACH = 5.5
SAMPLES_PER_PERIOD = 2.5


def record_interval(sim, names, source_time) -> int:
    """Time steps between two samples of the port voltages of an attached simulation.

    One: every step is recorded, and the S-parameters follow from the discrete equations of the
    port without any approximation. The records of all the ports stay on the card until the run
    ends. A run of millions of steps (a band that starts low, on a fine mesh) or one with
    hundreds of ports would need more for them than the solver stores for a time monitor
    (:data:`openem.scene.monitors.TIME_BUFFER_LIMIT_BYTES`); then this is the smallest interval
    with which the records fit together. The time step of such a run is far shorter than any
    period the pulse excites, so the samples lose nothing:
    :func:`openem.ports.sampled_average_transform`. If the interval would have to be so long
    that the samples no longer resolve the pulse, the answer is one again; a single record that
    is too large the solver refuses, and it names the size it would need.

    Args:
        sim: The simulation with its port monitors.
        names: Names of the port monitors.
        source_time: The pulse. One of another shape, or a Gaussian one that starts less than 5 standard
            deviations before its middle, is recorded at every step: its spectrum reaches further.
    """
    from openem.scene import boundaries
    from openem.scene import monitors as scene_monitors

    if name_of(source_time) != "GaussianPulse" or float(source_time.offset) < 5.0:
        return 1
    try:
        grid = boundaries.build_grid(sim)
    except Exception:  # noqa: BLE001  no grid can be made of it; the solver says why
        return 1
    mons = [m for m in sim.monitors if m.name in names]
    limit = scene_monitors.TIME_BUFFER_LIMIT_BYTES

    def need(step):
        return sum(scene_monitors.time_buffer_bytes(sim, m, grid, step) for m in mons)

    if not mons or need(1) <= limit:
        return 1
    top = float(source_time.freq0) + SPECTRUM_REACH * float(source_time.fwidth)
    most = int(1.0 / (SAMPLES_PER_PERIOD * top * float(sim.dt)))
    step = -(-need(1) // limit)
    while step <= most and need(step) > limit:
        step += 1
    return step if step <= most else 1


def _pulse_of(lib, source_time):
    """``source_time`` as a pulse of ``lib``, :mod:`openem.em` or ``tidy3d``."""
    if source_time is None or library(source_time) is lib:
        return source_time
    if name_of(source_time) != "GaussianPulse":
        raise ValueError(f"a simulation made with {lib.__name__} needs a source_time made with it; "
                         "only a Gaussian pulse is taken over from the other library")
    return lib.GaussianPulse(**{key: getattr(source_time, key) for key in (
        "amplitude", "phase", "freq0", "fwidth", "offset", "remove_dc_component")})


def _delayed(source_time, delay: float):
    """``source_time`` starting ``delay`` seconds later."""
    if not delay:
        return source_time
    have = [getattr(source_time, key, None) for key in ("offset", "fwidth", "freq0", "phase")]
    if delay < 0 or any(v is None for v in have):
        raise ValueError("a delay has to be positive, and it needs a Gaussian pulse")
    offset, fwidth, freq0, phase = (float(v) for v in have)
    # A Gaussian pulse is an envelope, whose offset counts in units of 1 / (2 pi fwidth), times a
    # carrier exp(-i (w0 t - phase)) that does not move with the envelope: move both.
    return source_time.updated_copy(offset=offset + 2.0 * np.pi * fwidth * delay,
                                    phase=phase + 2.0 * np.pi * freq0 * delay)


def _fed(source_time, feed: complex):
    """``source_time`` times ``feed``, whose angle is a lead: ``exp(+j w t)``."""
    if feed == 1:
        return source_time
    amplitude, phase = (getattr(source_time, key, None) for key in ("amplitude", "phase"))
    if amplitude is None or phase is None or not (np.isfinite(feed) and abs(feed) > 0):
        raise ValueError("a feed has to be a complex number other than 0, and it needs a pulse that has an "
                         "amplitude and a phase")
    return source_time.updated_copy(amplitude=float(amplitude) * abs(feed),
                                    phase=float(phase) - float(np.angle(feed)))


#: How far a feed may be from what was asked for at any frequency, as a part of it.
FEED_TOLERANCE = 1e-2


def _check_feeds(source_time, feeds: dict, freqs) -> None:
    """Refuse a feed that the pulse cannot give over the whole band. A phase moves the carrier under the
    envelope. That multiplies the spectrum of the real signal by one number only as far as the two halves of
    it, around the carrier and around minus the carrier, stay apart: in a band of about 1 to 2.5 or less."""
    length = 2.0 * float(source_time.offset) / (2.0 * np.pi * float(source_time.fwidth))
    step = 0.05 / (float(source_time.freq0) + 4.0 * float(source_time.fwidth))
    times = np.arange(0.0, length, step)

    def spectrum(pulse):
        return _core.transform(np.real(np.asarray(pulse.amp_time(times))), times, freqs)

    plain = spectrum(source_time)
    for name, feed in feeds.items():
        off = float(np.max(np.abs(spectrum(_fed(source_time, feed)) / (feed * plain) - 1.0)))
        if off > FEED_TOLERANCE:
            raise ValueError(
                f"the feed of port '{name}' would be off by {off:.0%} at an end of the band: a pulse that "
                "covers so wide a band cannot keep a phase of its own at every frequency. Take a narrower "
                "band, feed the ports with a delay, or drive them one at a time")


def attach(sim, ports, drive=None, source_time=None, delays: dict | None = None, freqs=None,
           feeds: dict | None = None):
    """A copy of ``sim`` that carries ``ports``, with the ports of ``drive`` excited.

    The copy holds, besides what ``sim`` already has:

    - the ports under ``attrs["openem"]``, which is where the scene builder reads them;
    - one current source at every driven port, which names its pulse; the first of them, in the
      order of ``ports``, is the one frequency-domain data are normalized by;
    - one time monitor per port that records the field on the port cells: at every step, or
      every few steps when the record of every step would be too large (:func:`record_interval`).

    Those are for the lumped ports. A wave port is a mode source, when it is driven, and a mode
    monitor at ``freqs`` (:func:`openem.waveports.objects`). Where the pulse is weak at one of them
    (:data:`WEAK`), the amplitude of the mode over time is recorded as well, and the run goes on until the
    pulse is over for good (:data:`GO_ON`).

    Args:
        sim: A simulation of :mod:`openem.em` or of Tidy3D, without sources of its own.
        ports: The :class:`LumpedPort` and :class:`WavePort` objects, driven or not.
        drive: Name of the port to excite, or the names of the ports to excite in the same run;
            None terminates every port and adds no source.
        source_time: The pulse of the excitation. Required when ``drive`` is given. Its amplitude and phase
            do not count where several ports are driven.
        delays: ``{port name: seconds}`` by which the pulse of a driven port starts later than
            ``source_time``; the ports that are not named start with it.
        feeds: ``{port name: complex}`` by which the source of a driven port is multiplied, at all
            frequencies alike; 1 at the ports that are not named. Its angle is a lead, as with the time
            dependence ``exp(+j w t)``. Only the feeds against each other count: the first driven port gets
            1, and the others what they have over that of the first. At a lumped port it is the voltage of
            the source in volts, at a wave port the amplitude of the wave it sends in, 1 for about 1 W
            (:func:`solve_together`).
        freqs: Frequencies at which wave ports are read, in Hz; needed when there are any. The ``feeds`` and
            the strength of the pulse are checked at them.
    """

    lib = library(sim)
    source_time = _pulse_of(lib, source_time)
    ports = list(ports)
    names = [p.name for p in ports]
    if len(set(names)) != len(names):
        raise ValueError(f"port names must be unique, got {names}")
    driven = _core.driven_names(drive)
    for name in driven:
        if name not in names:
            raise ValueError(f"the driven port '{name}' is not among the ports {names}")
    if len(set(driven)) != len(driven):
        raise ValueError(f"a port is driven once, got {list(driven)}")
    delays = dict(delays or {})
    feeds = dict(feeds or {})
    for what, named in (("delay", delays), ("feed", feeds)):
        for name in named:
            if name not in driven:
                raise ValueError(f"the {what} of port '{name}' names a port that is not driven")
    driven = [n for n in names if n in driven]
    if any(str(getattr(o, "name", None) or "").startswith((_core.NAME_PREFIX, _waves.NAME_PREFIX))
           for o in (*sim.sources, *sim.monitors)):
        raise ValueError("this simulation already carries ports; attach them to the original")
    if driven and len(sim.sources):
        raise ValueError(
            "a simulation driven through a port must not contain other sources: the readout "
            "normalizes by the port excitation")
    if driven and source_time is None:
        raise ValueError("a driven port needs a source_time")
    feeds = {name: complex(feed) for name, feed in feeds.items()}
    if driven and (feeds or len(driven) > 1):
        # The data of monitors keep the amplitude and the phase of the first source, while port quantities
        # are those for a source of 1. So it is 1 that the first source gets, and all data agree.
        if (getattr(source_time, "amplitude", 1.0), getattr(source_time, "phase", 0.0)) != (1, 0):
            source_time = source_time.updated_copy(amplitude=1.0, phase=0.0)
        first = feeds.get(driven[0], 1)
        _fed(source_time, first)                                            # refuses what is no feed
        feeds = {name: feeds.get(name, 1) / first for name in driven if feeds.get(name, 1) != first}
    if feeds and freqs is not None:
        _check_feeds(source_time, feeds, np.atleast_1d(np.asarray(freqs, dtype=np.float64)))
    guides = [p for p in ports if isinstance(p, WavePort)]
    if guides:
        if not is_own(sim):
            raise NotImplementedError("wave ports need a simulation made with openem.em")
        if freqs is None:
            raise ValueError("wave ports are read at given frequencies: name them with freqs")
        freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    pulses = {name: _fed(_delayed(source_time, float(delays.get(name, 0.0))), feeds.get(name, 1))
              for name in driven}
    made, monitors = {}, list(sim.monitors)                                 # the sources of every driven port
    absorbing = []
    weak = bool(driven) and freqs is not None and _weak(source_time, freqs)
    for p in guides:
        made[p.name], more = _waves.objects(sim, p, freqs, pulses.get(p.name), lib, weak)
        monitors += more
        absorbing += _waves.absorbers(sim, p, freqs, lib)
    ports = [p for p in ports if not isinstance(p, WavePort)]
    for p in ports:
        if p.name not in driven:
            continue
        # The source only names the pulse; the port sets its own amplitude on the grid. Newer
        # Tidy3D versions ask for the amplitude convention to be named: keep the present one.
        fields = getattr(lib.UniformCurrentSource, "model_fields", None) or \
            getattr(lib.UniformCurrentSource, "__fields__", {})
        extra = ({"current_amplitude_definition": "density"}
                 if "current_amplitude_definition" in fields else {})
        made[p.name] = [lib.UniformCurrentSource(
            center=tuple(float(v) for v in p.center), size=p.extent,
            polarization="E" + "xyz"[p.voltage_axis], source_time=pulses[p.name],
            name=_core.source_name(p.name), interpolate=True, **extra)]
    sources = [*sim.sources, *(src for name in driven for src in made[name])]
    drive = [p.name for p in ports if p.name in driven] or None             # the lumped ones, as it is stored
    drive = drive[0] if drive and len(drive) == 1 else drive
    for p in ports:
        monitors.append(lib.FieldTimeMonitor(
            center=tuple(float(v) for v in p.center), size=p.extent,
            fields=["E" + "xyz"[p.voltage_axis]], interval=1, colocate=False,
            name=_core.monitor_name(p.name)))
    attrs = dict(sim.attrs or {})
    if ports or not guides:
        spec = dict(attrs.get(_core.ATTRS_KEY) or {})
        spec["ports"] = [p.as_dict() for p in ports]
        spec["drive"] = drive
        attrs[_core.ATTRS_KEY] = spec
    closing = {"internal_absorbers": [*sim.internal_absorbers, *absorbing]} if absorbing else {}
    out = sim.updated_copy(sources=sources, monitors=monitors, attrs=attrs,
                           normalize_index=0 if sources else None, **closing)
    out = _record_on_the_port_planes(out, ports)
    recorded = {_core.monitor_name(p.name) for p in ports}
    step = record_interval(out, recorded, source_time) if drive is not None else 1
    if step > 1:
        out = out.updated_copy(monitors=[m.updated_copy(interval=step) if m.name in recorded else m
                                         for m in out.monitors])
    if weak and (until := _over(out) + GO_ON / float(np.max(freqs))) < float(out.run_time):
        # no run ends before all its monitors have begun
        last = lib.FieldTimeMonitor(name="__openem_after_the_pulse", center=out.sources[0].center,
                                    size=(0, 0, 0), start=until, interval=10 ** 6, fields=["Ex"])
        out = out.updated_copy(monitors=[*out.monitors, last])
    return out


def _record_on_the_port_planes(sim, ports):
    """A port without extent across its sheet is taken at the nearest grid plane
    (:func:`openem.ports.locate`), which need not be the plane it was drawn at: a grid keeps the
    faces of a thin conductor and has no line at its middle. The monitor of such a port is moved
    to that plane. Left where it was drawn, it would record the field between two planes, and
    the voltage of the port could not be read. The monitor of a port that is turned
    reaches to the next planes outside it, as its columns do."""
    from openem.grid import nearest_edge_index

    moved = {}
    lines = None
    for p in ports:
        center, size = [float(v) for v in p.center], list(p.extent)
        for d in range(3):
            if d == int(p.voltage_axis) or (float(p.size[d]) != 0.0 and not p.is_turned):
                continue
            if lines is None:
                lines = [np.asarray(getattr(sim.grid.boundaries, a), dtype=np.float64)
                         for a in "xyz"]
            if p.is_turned:
                near = np.searchsorted(lines[d], [center[d] - size[d] / 2, center[d] + size[d] / 2])
                low, high = lines[d][max(int(near[0]) - 1, 0)], lines[d][min(int(near[1]), lines[d].size - 1)]
                center[d], size[d] = float(low + high) / 2, float(high - low)
                continue
            try:
                at = float(lines[d][nearest_edge_index(lines[d] * UM, center[d] * UM)])
            except ValueError:
                continue                    # outside the domain: locating the port says so
            if abs(at - center[d]) > 1e-6 * float(np.min(np.diff(lines[d]))):
                center[d] = at
        if center != [float(v) for v in p.center] or size != list(p.extent):
            moved[_core.monitor_name(p.name)] = {"center": tuple(center), "size": tuple(size)}
    if not moved:
        return sim
    return sim.updated_copy(monitors=[m.updated_copy(**moved[m.name]) if m.name in moved
                                      else m for m in sim.monitors])


def _port_voltage(sim_data, grid, port) -> tuple[np.ndarray, np.ndarray]:
    """``(t, V)``: the voltage of ``port`` at every recorded step, in volts.

    A run with a phase shift between the cells of a periodic axis records complex fields, with
    ``u(x + L) = u(x) exp(+2 pi i k)`` for the shift ``k`` in turns. Read with the time dependence
    ``exp(-i w t)`` that is a wave travelling towards ``+x``: every cell lags the one before it.
    The transforms of this module belong to the time dependence ``exp(+j w t)``, so the voltage
    returned is the conjugate of the record, and what is derived from it describes that same
    wave: the S-parameters of a cell are ``sum_m S[cell m, cell 0] exp(+2 pi j k m)`` of the
    array without a shift (tests/test_periodic.py).
    """
    cells = _core.locate(grid, port)
    ax = cells.axis
    arr = getattr(sim_data[_core.monitor_name(port.name)], "E" + "xyz"[ax])
    pick = []
    for d, key in enumerate("xyz"):
        axis_obj = grid.axes[d]
        want = (axis_obj.centers if d == ax else axis_obj.edges[:-1])
        want = np.asarray(want, dtype=np.float64)[cells.lo[d]:cells.lo[d] + cells.n[d]] / UM
        have = np.asarray(arr.coords[key].values, dtype=np.float64)
        j = np.abs(have[None, :] - want[:, None]).argmin(axis=1)
        tol = 1e-6 * float(np.min(axis_obj.dl)) / UM
        if np.any(np.abs(have[j] - want) > tol):
            raise RuntimeError(
                f"port '{port.name}': the recorded field does not cover the port cells along "
                f"{key} (wanted {want.tolist()}, the monitor has {have.tolist()})")
        pick.append(j)
    vals = np.asarray(arr.values)
    vals = np.conj(vals) if np.iscomplexobj(vals) else vals.astype(np.float64)
    vals = vals[np.ix_(*pick)]                                            # (n0, n1, n2, nt), V/um
    volts = np.tensordot(cells.voltage_weights(), vals, axes=([0, 1, 2], [0, 1, 2])) / UM
    return np.asarray(arr.coords["t"].values, dtype=np.float64), volts


@dataclass
class PortData:
    """S-parameters and port quantities of a set of port runs.

    Attributes:
        ports: The ports, in the order of the matrix indices.
        freqs: ``(nf,)`` frequencies in Hz.
        s: ``(nf, nport, nport)`` S-matrix; ``s[:, i, j]`` is the wave leaving port ``i`` over the
            wave entering port ``j``. Columns of ports that were not driven are NaN.
        v: ``{driven port: (nport, nf)}`` port voltages per volt of source voltage. A wave port has
            no voltage: NaN in its rows, and no entry for a run driven through one.
        i: ``{driven port: (nport, nf)}`` currents the ports deliver to the structure, per volt of
            source voltage.
        voltage_time: ``{driven port: (t, (nport, nt))}`` port voltages in time, in volts, for a
            source pulse of unit amplitude.
        tail: ``{driven port: float}`` largest port voltage over the last 2 % of the run divided
            by the largest over the whole run.
        incident: ``{driven wave port: (nf,)}`` power that entered the structure through the port in
            its run, in watts: the scale of the other monitors of that run.
        line: ``{wave port: (nf,)}`` characteristic impedance of the line behind the port in ohm,
            ``2 P / |I|^2`` with the power of its mode and the current that runs one way; only
            where its plane has two conductors that do not touch.
        loss: ``{wave port: (nf,)}`` attenuation constant of its mode in 1/m (:meth:`attenuation`).
        truncation: ``{driven port: float}`` estimate of the largest error in that column of
            ``s`` from ending the record before the structure has rung down
            (:func:`openem.ports.truncation_error`, :func:`openem.waveports.ringing`). The curves carry
            ripple of about this size. Where the pulse is weak at one of the frequencies (:data:`WEAK`), what
            is missing comes from a fit of the last part of the record (:func:`openem.ports.foretold`). It is
            added to ``s``, ``v`` and ``i``, and this is how far the sum can be off. Elsewhere, with wave
            ports, what rings on at the cut-off of a guide is added (:mod:`openem.cutoff`), ``s`` is at every
            frequency that of the sum over the run that has come to rest, and the estimate is for that one
            (:func:`openem.waveports.settled`).
        sure: ``{driven port: float}`` the frequency in Hz from which on the error stays below
            :data:`TRUNCATION_NOTE`; NaN where that is not known.
        decayed: ``{driven port: bool}`` True when the run stopped early because the field had
            decayed to the simulation's ``shutoff`` level, False when it ran to ``run_time``. It
            tells which of the two to change when ``truncation`` is too large.
        where: ``{driven port: (low, high)}`` the lowest and the highest frequency in Hz at which the
            estimate is above :data:`TRUNCATION_NOTE`; empty where there is none. Where the pulse is weak at
            one of the frequencies, of those further up at which something rings. Without wave ports and with
            a strong pulse the estimate is one number for all frequencies, and this is empty.
        sim_data: ``{driven port: SimulationData}`` of each run.
    """

    ports: list
    freqs: np.ndarray
    s: np.ndarray
    v: dict = field(default_factory=dict)
    i: dict = field(default_factory=dict)
    voltage_time: dict = field(default_factory=dict)
    tail: dict = field(default_factory=dict)
    truncation: dict = field(default_factory=dict)
    decayed: dict = field(default_factory=dict)
    sure: dict = field(default_factory=dict)
    where: dict = field(default_factory=dict)
    sim_data: dict = field(default_factory=dict)
    incident: dict = field(default_factory=dict)
    line: dict = field(default_factory=dict)
    loss: dict = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.ports]

    @property
    def impedances(self) -> np.ndarray:
        return np.array([float(p.impedance) for p in self.ports])

    @property
    def driven(self) -> list[str]:
        """The ports that were driven, each in a run of its own."""
        return list(self.tail)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def _is_wave(self, name: str) -> bool:
        return isinstance(self.ports[self.index(name)], WavePort)

    def s_param(self, out: str, inp: str) -> np.ndarray:
        """``S[out, inp]`` over frequency."""
        return self.s[:, self.index(out), self.index(inp)]

    def reference_impedance(self, name: str) -> np.ndarray:
        """``(nf,)`` impedance in ohm that the S-parameters of port ``name`` refer to: that of a lumped
        port, and of a wave port the characteristic impedance of its line (``line``)."""
        if not self._is_wave(name):
            return np.full(self.freqs.size, self.impedances[self.index(name)], dtype=np.complex128)
        if name not in self.line:
            raise ValueError(f"the plane of port '{name}' does not have two conductors that are apart, so "
                             "its mode has no impedance of a line")
        return self.line[name]

    def attenuation(self, name: str) -> np.ndarray:
        """``(nf,)`` attenuation constant of the mode of wave port ``name`` in its guide, in 1/m: the wave
        falls by ``exp(-alpha s)`` over a length ``s``, which is ``8.686 alpha`` dB per metre. It has the
        loss of the media and of the walls at each frequency (``attenuation`` of
        :class:`openem.em.data.ModeData`), and is what de-embedding a length of the guide takes."""
        if name not in self.loss:
            raise ValueError(f"no attenuation is known for port '{name}': it is that of the guide of a wave "
                             "port in a run on a grid, whose walls are the same one cell further along it")
        return self.loss[name]

    def s_referred_to(self, impedance: float | dict = 50.0) -> np.ndarray:
        """``(nf, nport, nport)`` S-matrix for the reference impedance ``impedance`` in ohm: what a
        measurement in a system of that impedance shows. One number for all ports, or ``{port
        name: ohm}`` for some of them. Every port must have been driven."""
        if np.any(np.isnan(self.s)):
            raise ValueError("another reference impedance needs every port driven")
        new = dict(impedance) if isinstance(impedance, dict) else dict.fromkeys(self.names, impedance)
        unknown = sorted(set(new) - set(self.names))
        if unknown:
            raise ValueError(f"no ports {unknown}; the ports are {self.names}")
        old = np.ones(self.s.shape[:2], dtype=np.complex128)
        for name in new:
            old[:, self.index(name)] = self.reference_impedance(name)
        # a port that keeps its impedance goes from 1 to 1
        return renormalize(self.s, old, [float(new.get(name, 1.0)) for name in self.names])

    def z_in(self, name: str) -> np.ndarray:
        """Impedance port ``name`` sees looking into the structure while it is driven and the
        other ports are terminated. For a wave port it follows from its reflection and the
        impedance it was given, which has to be that of its line to mean anything."""
        k = self.index(name)
        if self._is_wave(name):
            g = self.s_param(name, name)
            return float(self.ports[k].impedance) * (1.0 + g) / (1.0 - g)
        return self.v[name][k] / self.i[name][k]

    def z_matrix(self) -> np.ndarray:
        """``(nf, nport, nport)`` open-circuit impedance matrix; needs every port driven."""
        if np.any(np.isnan(self.s)):
            raise ValueError("the impedance matrix needs every port driven")
        return _core.z_from_s(self.s, self.impedances)

    def vswr(self, name: str) -> np.ndarray:
        g = np.abs(self.s_param(name, name))
        return (1.0 + g) / (1.0 - g)

    def response(self, out: str, inp: str, times, signal) -> np.ndarray:
        """The wave that leaves port ``out`` at ``times`` (s) when ``signal(t)`` enters port ``inp``:
        :func:`openem.transient.response`, which also says what it asks of the frequencies."""
        return transient.response(self.freqs, self.s_param(out, inp), times, signal)

    def step_reflection(self, name: str, times, duration: float) -> tuple[np.ndarray, np.ndarray]:
        """What a time-domain reflectometer shows at port ``name``: the voltage there at ``times`` (s) while a
        step of 1 V that rises within ``duration`` enters, and the impedance it stands for, in ohms. The
        impedance at a time is that of the line as far away as the step has come and back; it is NaN
        until the step has begun."""
        sent = transient.rise(times, duration)
        back = self.response(name, name, times, lambda t: transient.rise(t, duration))
        z = float(self.ports[self.index(name)].impedance)
        begun = sent > 1e-2
        return sent + back, np.where(begun, z * (sent + back) / np.where(begun, sent - back, 1.0), np.nan)

    def power_available(self, name: str):
        """Available power of the source at port ``name`` for the 1 V normalization, in watts. For a
        wave port the power of the wave it sent in, ``(nf,)``."""
        if self._is_wave(name):
            return self.incident[name]
        return 1.0 / (8.0 * float(self.ports[self.index(name)].impedance))

    def power_accepted(self, name: str) -> np.ndarray:
        """Power port ``name`` delivers to the structure while driven, for the 1 V normalization."""
        k = self.index(name)
        if self._is_wave(name):
            return self.incident[name] * (1.0 - np.abs(self.s_param(name, name)) ** 2)
        return 0.5 * np.real(self.v[name][k] * np.conj(self.i[name][k]))

    def to_touchstone(self, path) -> str:
        """Write the S-matrix as a Touchstone file (``# Hz S RI R <ohms>``).

        All ports must share one impedance and every port must have been driven.
        """
        if np.any(np.isnan(self.s)):
            raise ValueError("a Touchstone file needs every port driven")
        r = self.impedances
        if not np.allclose(r, r[0]):
            raise ValueError("a Touchstone file needs one reference impedance for all ports")
        n = len(self.ports)
        lines = [f"! OpenEM, ports: {', '.join(self.names)}", f"# Hz S RI R {r[0]:g}"]
        for k, f in enumerate(self.freqs):
            # Touchstone orders a 2-port file S11 S21 S12 S22 and everything else row by row
            mat = self.s[k].T if n == 2 else self.s[k]
            vals = " ".join(f"{z.real:.9e} {z.imag:.9e}" for z in mat.ravel())
            lines.append(f"{f:.9e} {vals}")
        text = "\n".join(lines) + "\n"
        with open(path, "w") as fh:
            fh.write(text)
        return str(path)

    def save(self, path) -> str:
        """Write the port quantities to one ``.npz`` file; the field data are not included."""
        driven = self.driven
        data = {"freqs": self.freqs, "s": self.s, **_ports_to_arrays(self.ports),
                "driven": np.array([self.index(name) for name in driven], dtype=np.int64)}
        for name in driven:
            k = self.index(name)
            if name in self.incident:
                data[f"incident_{k}"] = self.incident[name]
            if name in self.v:
                data[f"v_{k}"], data[f"i_{k}"] = self.v[name], self.i[name]
                data[f"t_{k}"], data[f"vt_{k}"] = self.voltage_time[name]
            data[f"tail_{k}"] = np.float64(self.tail[name])
            data[f"truncation_{k}"] = np.float64(self.truncation.get(name, np.nan))
            data[f"decayed_{k}"] = np.bool_(self.decayed.get(name, False))
            data[f"sure_{k}"] = np.float64(self.sure.get(name, np.nan))
            data[f"where_{k}"] = np.array(self.where.get(name, ()), dtype=np.float64)
        for name, values in self.line.items():
            data[f"line_{self.index(name)}"] = values
        for name, values in self.loss.items():
            data[f"loss_{self.index(name)}"] = values
        with open(path, "wb") as fh:
            np.savez_compressed(fh, **data)
        return str(path)

    @classmethod
    def load(cls, path) -> "PortData":
        """Read a file written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            ports = _ports_from_arrays(z)
            out = cls(ports=ports, freqs=z["freqs"], s=z["s"],
                      line={p.name: z[f"line_{k}"] for k, p in enumerate(ports) if f"line_{k}" in z.files},
                      loss={p.name: z[f"loss_{k}"] for k, p in enumerate(ports) if f"loss_{k}" in z.files})
            for k in z["driven"]:
                name = ports[int(k)].name
                if f"incident_{k}" in z.files:
                    out.incident[name] = z[f"incident_{k}"]
                if f"v_{k}" in z.files:
                    out.v[name], out.i[name] = z[f"v_{k}"], z[f"i_{k}"]
                    out.voltage_time[name] = (z[f"t_{k}"], z[f"vt_{k}"])
                out.tail[name] = float(z[f"tail_{k}"])
                # files written before these were recorded
                out.sure[name] = float(z[f"sure_{k}"]) if f"sure_{k}" in z.files else float("nan")
                out.truncation[name] = (float(z[f"truncation_{k}"])
                                        if f"truncation_{k}" in z.files else float("nan"))
                out.decayed[name] = bool(z[f"decayed_{k}"]) if f"decayed_{k}" in z.files else False
                out.where[name] = tuple(z[f"where_{k}"].tolist()) if f"where_{k}" in z.files else ()
        return out


@dataclass
class ActiveData:
    """Port quantities of one run in which several ports were driven at the same time.

    All of them, and the data of the monitors, are per unit of the source of the reference port, the first
    driven port in the order of ``ports``: 1 V if it is a lumped port, a wave of about 1 W if it is a wave
    port (:func:`solve_together`).

    The two kinds of ports have one picture in common, the wave that enters the structure
    (:meth:`entering`) and the one that leaves it (:meth:`leaving`), as amplitudes whose square is a power.
    Reflections and powers follow from these.

    Attributes:
        ports: The ports, driven or not.
        freqs: ``(nf,)`` frequencies in Hz.
        driven: Names of the driven ports, in the order of ``ports``.
        reflection: ``(nport, nf)`` active reflection coefficient: at a driven port, the wave it
            sends back over the wave it sends in, while all the others are driven as well. NaN at
            the ports that were not driven.
        source: ``(nport, nf)`` source voltage of every lumped port: 1 at the reference port,
            ``exp(-j 2 pi f delay)`` at a port that starts ``delay`` after it, the quotient of the feeds
            where the ports have different ones, 0 at a port that was not driven. A wave port has no
            voltage: NaN in its rows, here and in ``v`` and ``i``.
        v: ``(nport, nf)`` port voltages.
        i: ``(nport, nf)`` currents the ports deliver to the structure.
        voltage_time: ``(t, (number of lumped ports, nt))`` port voltages in time, in volts, for a source
            pulse of unit amplitude; empty if all are wave ports.
        tail: Largest port voltage over the last 2 % of the run divided by the largest over the
            whole run; of wave ports the amplitude of the waves through their planes.
        decayed: True when the run stopped early because the field had decayed to the
            simulation's ``shutoff`` level.
        sim_data: The ``SimulationData`` of the run. Where the reference port has a delay itself, its fields
            have the phase ``exp(2 pi i freq0 delay)`` more than those for a source of 1.
        truncation: Estimate of the largest error of the reflections that comes from ending the run before
            the structure had rung down, as in :class:`PortData`.
        sure: The frequency in Hz from which on that error stays below :data:`TRUNCATION_NOTE`; NaN where
            that is not known.
        where: The lowest and the highest frequency at which it is above that, as in :class:`PortData`.
        waves: ``{wave port: (2, nf)}`` the waves of its mode that enter the structure and leave it at its
            plane, in the square root of a watt.
    """

    ports: list
    freqs: np.ndarray
    driven: list
    reflection: np.ndarray
    source: np.ndarray
    v: np.ndarray
    i: np.ndarray
    voltage_time: tuple = ()
    tail: float = 0.0
    decayed: bool = False
    sim_data: object = None
    truncation: float = float("nan")
    sure: float = float("nan")
    where: tuple = ()
    waves: dict = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.ports]

    @property
    def impedances(self) -> np.ndarray:
        return np.array([float(p.impedance) for p in self.ports])

    def index(self, name: str) -> int:
        return self.names.index(name)

    def entering(self, name: str) -> np.ndarray:
        """``(nf,)`` the wave that enters the structure through port ``name``, in the square root of a watt:
        ``Vs / sqrt(8 R)`` at a lumped port with the source voltage ``Vs``, whose square is the power the
        source can give. At a wave port it is the amplitude of its mode at the plane of the port, going in.
        That is what its source sends, which lies a few cells behind the plane, with the part of what left
        the structure that the absorber behind the port sends back: so a wave port that is not driven has
        an entering wave too, a part in a thousand or so of the one that leaves there."""
        if name in self.waves:
            return self.waves[name][0]
        k = self.index(name)
        return self.source[k] / np.sqrt(8.0 * self.impedances[k])

    def leaving(self, name: str) -> np.ndarray:
        """``(nf,)`` the wave that leaves the structure through port ``name``, in the square root of a watt:
        ``V / sqrt(2 R)`` less :meth:`entering` at a lumped port with the voltage ``V``, the amplitude of
        the mode going out at a wave port."""
        if name in self.waves:
            return self.waves[name][1]
        k = self.index(name)
        return self.v[k] / np.sqrt(2.0 * self.impedances[k]) - self.entering(name)

    def z_in(self, name: str) -> np.ndarray:
        """:meth:`active_impedance`, by the name it has in :class:`PortData`."""
        return self.active_impedance(name)

    def s_param(self, out: str, inp: str) -> np.ndarray:
        """The wave that leaves port ``out`` over the wave that enters the driven port ``inp``, with all the
        others driven as well: at one port its active reflection coefficient."""
        if {out, inp} & set(self.waves):
            return self.leaving(out) / self.entering(inp)
        k, j = self.index(out), self.index(inp)
        leaves = self.v[k] - 0.5 * self.source[k]
        return leaves / (0.5 * self.source[j]) * np.sqrt(self.impedances[j] / self.impedances[k])

    def active_reflection(self, name: str) -> np.ndarray:
        """Active reflection coefficient of the driven port ``name`` over frequency."""
        return self.reflection[self.index(name)]

    def active_impedance(self, name: str) -> np.ndarray:
        """Impedance the driven port ``name`` sees while the others are driven as well. For a wave port it
        follows from its reflection and the impedance it was given, as in :meth:`PortData.z_in`."""
        k = self.index(name)
        if name in self.waves:
            return float(self.ports[k].impedance) * (1.0 + self.reflection[k]) / (1.0 - self.reflection[k])
        return self.v[k] / self.i[k]

    def _lumped(self) -> list[int]:
        return [k for k, name in enumerate(self.names) if name not in self.waves]

    def power_available(self) -> np.ndarray:
        """``(nf,)`` power available from all the sources together, in watts: that of the waves that enter
        at the driven ports."""
        rows = self._lumped()
        out = np.sum(np.abs(self.source[rows]) ** 2 / (8.0 * self.impedances[rows][:, None]), axis=0)
        for name in set(self.driven) & set(self.waves):
            out = out + np.abs(self.entering(name)) ** 2
        return out

    def power_accepted(self) -> np.ndarray:
        """``(nf,)`` power the driven ports deliver to the structure, in watts: what enters there less what
        comes back. What the terminations of the other ports take out again is not subtracted."""
        rows = [self.index(name) for name in self.driven if name not in self.waves]
        out = 0.5 * np.real(np.sum(self.v[rows] * np.conj(self.i[rows]), axis=0))
        for name in set(self.driven) & set(self.waves):
            out = out + np.abs(self.entering(name)) ** 2 - np.abs(self.leaving(name)) ** 2
        return out

    def save(self, path) -> str:
        """Write the port quantities to one ``.npz`` file; the field data are not included."""
        data = {"together": np.array([self.index(name) for name in self.driven], dtype=np.int64),
                "freqs": self.freqs, **_ports_to_arrays(self.ports),
                "reflection": self.reflection, "source": self.source, "v": self.v, "i": self.i,
                "tail": np.float64(self.tail), "truncation": np.float64(self.truncation),
                "decayed": np.bool_(self.decayed), "sure": np.float64(self.sure),
                "where": np.array(self.where, dtype=np.float64)}
        if self.voltage_time:
            data["t"], data["vt"] = self.voltage_time
        for name, both in self.waves.items():
            data[f"waves_{self.index(name)}"] = both
        with open(path, "wb") as fh:
            np.savez_compressed(fh, **data)
        return str(path)

    @classmethod
    def load(cls, path) -> "ActiveData":
        """Read a file written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            ports = _ports_from_arrays(z)
            return cls(ports=ports, freqs=z["freqs"], driven=[ports[k].name for k in z["together"]],
                       **{key: z[key] for key in ("reflection", "source", "v", "i")},
                       voltage_time=(z["t"], z["vt"]) if "t" in z.files else (), tail=float(z["tail"]),
                       truncation=float(z["truncation"]), decayed=bool(z["decayed"]),
                       sure=float(z["sure"]) if "sure" in z.files else float("nan"),
                       where=tuple(z["where"].tolist()) if "where" in z.files else (),
                       waves={p.name: z[f"waves_{k}"] for k, p in enumerate(ports)
                              if f"waves_{k}" in z.files})


#: What only some wave ports have; a file holds NaN for the others.
_OF_SOME_GUIDES = ("near_index", "polarization", "closed")


def _ports_to_arrays(ports) -> dict:
    """The ports as entries of an ``.npz`` file."""
    guides = [isinstance(p, WavePort) for p in ports]
    out = {"port_names": np.array([p.name for p in ports], dtype=np.str_),
           "port_center": np.array([p.center for p in ports], dtype=np.float64),
           "port_size": np.array([p.size for p in ports], dtype=np.float64),
           "port_axis": np.array([p.axis if w else p.voltage_axis for p, w in zip(ports, guides)],
                                 dtype=np.int64),
           "port_impedance": np.array([float(p.impedance) for p in ports]),
           "port_turn": np.array([getattr(p, "turn", 0.0) for p in ports], dtype=np.float64)}
    if any(guides):
        # of every wave port: into the structure along the guide, and its mode; 0 if lumped
        out["port_guide"] = np.array([(1 if p.direction == "+" else -1, p.mode_index) if w else (0, 0)
                                      for p, w in zip(ports, guides)], dtype=np.int64)
    for name in _OF_SOME_GUIDES:
        given = [getattr(p, name, None) for p in ports]
        if any(v is not None and v is not False for v in given):
            out[f"port_{name}"] = np.array([np.nan if v is None else v for v in given], dtype=np.float64)
    return out


def _ports_from_arrays(z) -> list:
    """The ports of a file that :func:`_ports_to_arrays` has a part in."""
    guide = z["port_guide"] if "port_guide" in z.files else np.zeros((len(z["port_names"]), 2), int)
    turns = z["port_turn"] if "port_turn" in z.files else np.zeros(len(z["port_names"]))
    some = [{} for _ in z["port_names"]]
    for name in _OF_SOME_GUIDES:
        if f"port_{name}" in z.files:
            for entry, v in zip(some, z[f"port_{name}"].tolist()):
                if not np.isnan(v):
                    entry[name] = bool(v) if name == "closed" else v
    return [LumpedPort(name=str(n), center=tuple(c), size=tuple(s), voltage_axis=int(a),
                       impedance=float(r), turn=float(turn)) if not way else
            WavePort(name=str(n), center=tuple(c), size=tuple(s), direction="+" if way > 0 else "-",
                     mode_index=int(mode), impedance=float(r), **more)
            for n, c, s, a, r, turn, more, (way, mode) in zip(
                z["port_names"], z["port_center"], z["port_size"], z["port_axis"],
                z["port_impedance"], turns, some, guide)]


def load(path) -> "PortData | ActiveData":
    """Read a file that :meth:`PortData.save` or :meth:`ActiveData.save` has written."""
    with np.load(path, allow_pickle=False) as z:
        kind = ActiveData if "together" in z.files else PortData
    return kind.load(path)


def between(freqs, s, at, tolerance: float = 1e-7) -> np.ndarray:
    """A response between the frequencies it was solved at, such as the S-parameters of a few solutions
    with finite elements, as a smooth curve.

    Near any band the response of a structure is a ratio of two polynomials of the frequency. Finding
    that ratio takes few samples even where a narrow resonance lies between them, at which a spline
    fails. It is the algorithm AAA of Nakatsukasa, Sete and Trefethen (SIAM J. Sci. Comput. 40, A1494,
    2018) with the same poles for all entries; a cubic spline takes up what such a ratio, with half as
    many poles as samples at most, leaves over at the samples.

    Args:
        freqs: ``(nf,)`` increasing frequencies.
        s: ``(nf, ...)`` the response there, such as ``PortData.s``.
        at: Frequencies between the first and the last one of ``freqs``.
        tolerance: No more poles once the ratio is this close to the samples, over their largest
            magnitude: samples that carry noise need a larger one.

    Returns:
        ``(len(at), ...)``. Solve at more frequencies to see whether the curve still changes.
    """
    from scipy.interpolate import CubicSpline

    f, samples = np.asarray(freqs, dtype=np.float64), np.asarray(s, dtype=np.complex128)
    at = np.atleast_1d(np.asarray(at, dtype=np.float64))
    if len(f) < 3 or np.any(np.diff(f) <= 0) or len(samples) != len(f):
        raise ValueError("between needs a response at three or more increasing frequencies")
    if at.min() < f[0] or at.max() > f[-1]:
        raise ValueError("between does not go beyond the first and the last of freqs: solve over a "
                         "wider band")
    x, to = ((2 * v - f[0] - f[-1]) / (f[-1] - f[0]) for v in (f, at))
    values = samples.reshape(len(f), -1)
    fit, picked, weights = np.tile(values.mean(axis=0), (len(f), 1)), [], None
    while len(picked) < (len(f) + 1) // 2:
        error = np.abs(values - fit).max(axis=1)
        if picked and error.max() <= tolerance * np.abs(values).max():
            break
        error[picked] = -1.0
        picked.append(int(np.argmax(error)))
        rest = np.setdiff1d(np.arange(len(f)), picked)
        near = 1 / (x[rest, None] - x[picked])
        system = ((values[rest, None] - values[picked]) * near[..., None]).transpose(0, 2, 1)
        weights = np.linalg.svd(system.reshape(-1, len(picked)))[2][-1].conj()
        fit = values.copy()
        fit[rest] = (near * weights) @ values[picked] / (near @ weights)[:, None]
    out = CubicSpline(f, values - fit)(at)
    known = np.searchsorted(f, at)
    there = f[known] == at
    out[there] = values[known[there]]
    near = 1 / (to[~there, None] - x[picked])
    out[~there] += (near * weights) @ values[picked] / (near @ weights)[:, None]
    return out.reshape(len(at), *samples.shape[1:])


def resonances(freqs, s, level_db: float = -10.0, depth_db: float = -3.0) -> list[dict]:
    """The dips of a reflection coefficient over frequency.

    Args:
        freqs: ``(nf,)`` increasing frequencies.
        s: ``(nf,)`` reflection coefficient, such as ``PortData.s_param(name, name)``.
        level_db: The band of a dip is where the reflection stays below this level.
        depth_db: Only minima at or below this level count as dips.

    Returns:
        One entry per dip, by increasing frequency: ``frequency`` (refined between the samples),
        ``level_db`` (the reflection at the sample of the minimum), and, when the dip reaches
        ``level_db``, the band edges ``band_lo`` and ``band_hi`` (None where the band runs past
        the end of ``freqs``), with ``bandwidth`` and ``fractional_bandwidth`` when both are
        known. A minimum at the first or last frequency does not count: the dip may lie outside.
    """
    f = np.asarray(freqs, dtype=np.float64)
    mag2 = np.abs(np.asarray(s)) ** 2
    db = 10.0 * np.log10(np.maximum(mag2, 1e-30))
    out = []
    for k in range(1, f.size - 1):
        if not (db[k] <= db[k - 1] and db[k] < db[k + 1] and db[k] <= depth_db):
            continue
        # vertex of the parabola through the three samples of |s|^2 around the minimum
        a, b, c = mag2[k - 1], mag2[k], mag2[k + 1]
        curve = a - 2.0 * b + c
        shift = float(np.clip(0.5 * (a - c) / curve, -0.5, 0.5)) if curve > 0 else 0.0
        step = f[k + 1] - f[k] if shift >= 0 else f[k] - f[k - 1]
        entry = {"frequency": float(f[k] + shift * step), "level_db": float(db[k]),
                 "band_lo": None, "band_hi": None, "bandwidth": None,
                 "fractional_bandwidth": None}
        if db[k] <= level_db:
            lo = k
            while lo > 0 and db[lo - 1] <= level_db:
                lo -= 1
            hi = k
            while hi < f.size - 1 and db[hi + 1] <= level_db:
                hi += 1
            if lo > 0:
                t = (level_db - db[lo - 1]) / (db[lo] - db[lo - 1])
                entry["band_lo"] = float(f[lo - 1] + t * (f[lo] - f[lo - 1]))
            if hi < f.size - 1:
                t = (level_db - db[hi]) / (db[hi + 1] - db[hi])
                entry["band_hi"] = float(f[hi] + t * (f[hi + 1] - f[hi]))
            if entry["band_lo"] is not None and entry["band_hi"] is not None:
                entry["bandwidth"] = entry["band_hi"] - entry["band_lo"]
                entry["fractional_bandwidth"] = entry["bandwidth"] / (
                    0.5 * (entry["band_hi"] + entry["band_lo"]))
        out.append(entry)
    return out


#: From which estimated error of the S-parameters on something is said about it.
TRUNCATION_NOTE = 1e-2


def lower_band(ports, freqs, sure: float) -> tuple[float, float] | None:
    """``(from, seconds)``: the frequencies below ``sure`` as a band of their own, where it starts and how
    long its run has to be at least: half as long again as its pulse, to see how what follows goes on. None
    where there are none.

    Behind 50 ohm, 10 nF are off by 0.17 in a run as long as the pulse and by 4e-5 in this one."""
    low = float(np.min(freqs))
    if not low < sure:
        return None
    pulse = default_source_time([low, sure], ports=ports)
    return low, float(1.5 * (pulse.offset + np.sqrt(-2.0 * np.log(OVER))) / (2.0 * np.pi * pulse.fwidth))


def _lasted(data, name: str) -> float:
    """How long the run lasted that drove the port ``name`` of a :class:`PortData` or an :class:`ActiveData`,
    in seconds; NaN where no voltage was recorded."""
    record = data.voltage_time.get(name, ()) if isinstance(data.voltage_time, dict) else data.voltage_time
    return float(record[0][-1]) if len(record) and len(record[0]) else float("nan")


def _off_between(freqs, error) -> tuple:
    """``(low, high)``: the lowest and the highest of ``freqs`` at which the estimated ``error`` is above
    :data:`TRUNCATION_NOTE`; empty where there is none."""
    bad = freqs[error > TRUNCATION_NOTE]
    return (float(bad.min()), float(bad.max())) if bad.size else ()


def truncation_note(error: float, decayed: bool, sure: float = float("nan"),
                    lower: tuple[float, float] | None = None, lasted: float = float("nan"),
                    where: tuple = ()) -> str | None:
    """What to tell the user when a run ended before the structure had rung down, or None.

    ``error`` is :attr:`PortData.truncation`. A run that ends at a ``shutoff`` of 1e-6 (the
    default of a description, :data:`openem.spec.SHUTOFF`) has let the ringing fall to about a
    thousandth of its amplitude. How good the S-parameters are then depends on the structure: to one or
    two thousandths for a patch antenna, while the power that leaves a low-pass filter without loss sums to
    1.0055, and to 1.0005 at a shutoff of 1e-8. At Tidy3D's default of 1e-5 it is several thousandths.
    Nothing is said below :data:`TRUNCATION_NOTE`. Which setting to change depends on what ended the run.
    ``sure`` is :attr:`PortData.sure`, the frequency below which the pulse is too weak, ``lower`` the band
    below it (:func:`lower_band`), and ``lasted`` how long the run was, in seconds. ``where`` is
    :attr:`PortData.where`, the frequencies that the error belongs to.
    """
    if not error > TRUNCATION_NOTE:
        return None
    at = ""
    if where:
        low, high = (f"{f / 1e9:.4g}" for f in where)
        at = f" at {low} GHz" if low == high else f" between {low} and {high} GHz"
    if np.isfinite(sure):
        below = "the frequencies below as a band of their own, which takes a longer run"
        if lower is not None:
            below = (f"{lower[0] / 1e9:.3g} to {sure / 1e9:.3g} GHz as a band of its own, with a run_time "
                     f"above {lower[1] * 1e9:.2g} ns")
            if lasted > 0:
                below += f", {lower[1] / lasted:.2g} times as long as this run"
        return (f"below {sure / 1e9:.3g} GHz the S-parameters are not reliable, they can be off by up to "
                f"{error:.2g}: the pulse has hardly anything there. Start the band at {sure / 1e9:.3g} GHz, "
                f"or solve {below}. A lower shutoff helps as long as the fields still ring"
                + (f", as they do{at}" if at else ""))
    if decayed:
        return ("the run stopped at its shutoff level before the structure had rung down; the "
                f"S-parameters are off by up to about {error:.2g}{at}. Lower shutoff")
    return ("the run reached run_time before the structure had rung down; the S-parameters are "
            f"off by up to about {error:.2g}{at}. Increase run_time")


#: Part of a high impedance that the resistor of a port may hide before something is said about it.
UNEVEN_NOTE = 0.1


def uneven_gap_note(data, name: str) -> str | None:
    """What to tell the user when the resistance of the driven port ``name`` is too high for what it reads, or
    None. The resistor fills the gap evenly, so where the field of the gap is uneven it takes more than
    ``V^2 / R`` (:func:`openem.ports.uneven_loss`), and a high impedance comes out too low. ``data`` is a
    :class:`PortData` or an :class:`ActiveData`; without its simulations nothing is said."""
    from openem.scene import boundaries

    port = data.ports[data.index(name)]
    if isinstance(port, WavePort) or not data.sim_data:
        return None
    sim = data.sim_data[name].simulation if isinstance(data.sim_data, dict) else data.sim_data.simulation
    cells = _core.locate(boundaries.build_grid(sim), port)
    gap = library(sim).Box(center=port.center, size=port.extent)
    eps = np.real(sim.epsilon(gap, coord_key="E" + "xyz"[cells.axis], freq=float(np.median(data.freqs))))
    size = np.abs(data.z_in(name))
    sides = [float(v) * UM for d, v in enumerate(port.extent) if d != cells.axis]
    width = max(*sides, float(np.sqrt(np.median(cells.area[cells.taken]))))     # a line is a cell wide
    share = (_core.uneven_loss(width, max(1.0, float(np.max(eps))), port.impedance, data.freqs)
             * size / float(port.impedance))
    k = int(np.nanargmax(share))
    if not share[k] > UNEVEN_NOTE:
        return None
    lower = float(port.impedance) * UNEVEN_NOTE / 2 / share[k]
    return (f"its resistor of {float(port.impedance):g} ohm fills the gap evenly and takes more than V^2/R "
            f"where the field there is uneven: the {size[k]:.3g} ohm at {data.freqs[k] / 1e9:.4g} GHz may be "
            f"too low by a part of about {share[k]:.2g}. Give the port {lower:.2g} ohm or less")


#: By how much the powers at the ports may miss what goes in, as a part of it, before something is said.
BALANCE_NOTE = 0.05


def _keeps_its_power(sim, freqs) -> bool:
    """Whether nothing in ``sim`` but its ports can take power: no medium with a loss, no lumped element, and
    no boundary that absorbs. False also for a kind of medium that is not looked into."""
    from openem.scene.boundaries import boundary_types
    from openem.scene.media import is_lossy_metal
    from openem.scene.poles import is_pec_like

    closed = {"PECBoundary", "PMCBoundary", "Periodic", "BlochBoundary"}
    if not all(side in closed for sides in boundary_types(sim) for side in sides) or any(
            getattr(sim, name, ()) for name in ("internal_absorbers", "lumped_elements")):
        return False
    for medium in {id(m): m for m in (sim.medium, *(s.medium for s in sim.structures))}.values():
        if is_lossy_metal(medium):
            return False
        if is_pec_like(medium):
            continue
        if name_of(medium) not in ("Medium", "Sellmeier", "Lorentz", "PoleResidue") or np.any(
                np.asarray(getattr(medium, "magnetic_conductivity", 0.0))):
            return False
        eps = np.array([complex(np.mean(medium.eps_model(float(f)))) for f in np.ravel(freqs)[[0, -1]]])
        if np.any(np.abs(eps.imag) > 1e-9 * np.abs(eps)):
            return False
    return True


def balance_note(data, name: str) -> str | None:
    """What to tell the user when the powers that leave through the ports do not add up to what goes in
    through the driven port ``name``, or None. They must where nothing else takes power
    (:func:`_keeps_its_power`), and in no passive structure do they add up to more. ``data`` is a
    :class:`PortData`; without its simulations the sum is only held against the latter."""
    power = (np.abs(data.s[:, :, data.index(name)]) ** 2).sum(axis=1)
    if not np.all(np.isfinite(power)):
        return None
    allowed = max(BALANCE_NOTE, 4 * np.nan_to_num(float(data.truncation.get(name, 0.0))))
    off = power - 1
    if name not in data.sim_data or not _keeps_its_power(data.sim_data[name].simulation, data.freqs):
        off = np.maximum(off, 0)
    k = int(np.argmax(np.abs(off)))
    if not abs(off[k]) > allowed:
        return None
    why = "nothing else in this model takes power" if off[k] < 0 else "a passive structure returns no more"
    return (f"the powers at all ports add up to {power[k]:.3g} times what goes in, at "
            f"{data.freqs[k] / 1e9:.4g} GHz, and {why}: the S-parameters are wrong by about the difference. "
            "Look at how the ports stand on their conductors, and try smaller cells there")


def _nominal_samples(sim, monitor: str) -> int:
    """Number of samples a time monitor records when the run is not stopped early."""
    mon = next(m for m in sim.monitors if m.name == monitor)
    beg, end = (int(v) for v in mon.time_inds(sim.steps if is_own(sim) else np.asarray(sim.tmesh)))
    step = int(mon.interval)
    return (max(end - beg, 0) + step - 1) // step


def _record(data, ports, freqs, run: str) -> tuple:
    """The port voltages of one run and their transforms.

    Returns:
        ``(t, v, t_half, v_step, v_bar, t_source)``: the recorded times and the ``(nport, nt)``
        voltages; the voltages averaged over each step with their times, and the ``(nport, nf)``
        transform of those; and the half steps at which the source is known.
    """
    from openem.scene import boundaries

    sim = data.simulation
    grid = boundaries.build_grid(sim)
    series = [_port_voltage(data, grid, p) for p in ports]
    t = series[0][0]
    if t.size < 2:
        raise RuntimeError(f"port run '{run}' recorded fewer than two time samples")
    dt = float(sim.dt)
    every = max(1, int(round(float(t[1] - t[0]) / dt)))                 # steps between two samples
    if abs(float(t[1] - t[0]) - every * dt) > 1e-9 * dt or abs(float(t[0])) > 1e-9 * dt:
        raise RuntimeError(
            f"port run '{run}': the port voltage has to be recorded from t = 0 at a whole "
            f"number of steps (got t[0] = {t[0]!r}, step {t[1] - t[0]!r}, dt = {dt!r})")
    v = np.stack([s_[1] for s_ in series])                              # (nport, nt)
    if not v.any():                         # what a run that diverged comes back with, see failed_data
        raise RuntimeError(f"port run '{run}' has no voltage at any port: the run has failed")
    if every == 1:
        t_half = t[:-1] + 0.5 * dt
        v_step = _core.half_step_average(v)
        v_bar = _core.transform(v_step, t_half, freqs)                  # (nport, nf)
        t_source = t_half
    else:
        # Sampled record: the same quantities on the same scale. The source is known at
        # every half step up to the last sample; each sample stands for ``every`` steps.
        t_half, v_step = t, every * v
        v_bar = _core.sampled_average_transform(v, t, dt, freqs)
        t_source = (np.arange((t.size - 1) * every) + 0.5) * dt
    return t, v, t_half, v_step, v_bar, t_source


def _sums(record: tuple, dt: float, freqs, stops) -> np.ndarray:
    """``(3, nport, nf)``: the ``v_bar`` of a :func:`_record` by the three sums of
    :func:`openem.cutoff.sums`, with the cut-offs ``stops`` of the guides."""
    t, v, _, _, v_bar, _ = record
    return np.stack([v_bar + np.cos(np.pi * freqs * dt) / dt * rest
                     - _core.sampled_average_transform(out, t, dt, freqs)
                     for out, rest in cutoff.sums(v, t, t[-1], stops, freqs)])


def _source_transform(sim, name: str, t_source, freqs) -> np.ndarray:
    """``(nf,)`` transform of the source voltage of the driven port ``name``."""
    src = next(s for s in sim.sources if s.name == _core.source_name(name))
    vs = np.real(np.asarray(src.source_time.amp_time(t_source))).astype(np.float64)
    return _core.transform(vs, t_source, freqs)


def _source_transforms(sim, names, t_source, freqs) -> np.ndarray:
    """``(len(names), nf)`` transforms of the pulses of the driven ports ``names``, source voltages of the
    lumped ones, taken in one product: one transform per port takes longer than the run when hundreds are
    driven."""
    by_name = {s.name: s for s in sim.sources}
    vs = np.stack([np.real(np.asarray(
        (by_name.get(_core.source_name(name)) or by_name[_waves.source_name(name)])
        .source_time.amp_time(t_source))).astype(np.float64) for name in names])
    return _core.transform(vs, t_source, freqs)


#: Below this share of its largest spectrum a pulse is weak: there what still rings when a run ends counts
#: for much more than where the pulse is strong. The usual pulse is so in a band that starts below a fortieth
#: of its upper end, with wave ports a twelfth.
WEAK = 0.02
#: How long before its middle a pulse starts at least that is weak in the band, in standard deviations. It is
#: cut off there, which gives it a part at 0 Hz: 1e-6 of its largest spectrum at the usual 5, a third of what
#: it has at a hundred-thousandth of the upper end of the band, and 1e-11 then. What such a pulse leaves on
#: the inner conductor of a line stays there as a charge. And with the carrier at its largest in the middle
#: the parts of the spectrum from both signs of the frequency add up below the band; at some other starts
#: they cancel.
EARLY = 6.0
#: A pulse is over when it stays below this part of its largest value.
OVER = 1e-8
#: A run whose pulse is weak somewhere goes on for this many periods of the highest frequency after the pulse:
#: cut off at the thousandth of its height at which a run may end otherwise, the pulse has another spectrum
#: there, and what follows it has to be seen for a while to tell how it goes on. 6 were enough for a cable of
#: 21 mm up to 10 GHz with a capacitor, a short or a second port at its end.
GO_ON = 8


def _weak(source_time, freqs) -> bool:
    """Whether a pulse is :data:`WEAK` at one of ``freqs``. A Gaussian one is taken as it is when it starts
    at the usual 5 widths before its middle: with the carrier in another phase it can have four times as much
    there, and the structure rings for just as long."""
    if name_of(source_time) == "GaussianPulse":
        source_time = source_time.updated_copy(offset=5.0, phase=0.0)
    return float(pulse_share(source_time, freqs).min()) < WEAK


def _over(sim) -> float:
    """When the last source of a run is over, in seconds."""
    t = np.arange(int(sim.num_time_steps)) * float(sim.dt)
    sizes = [np.abs(np.asarray(s.source_time.amp_time(t))) for s in sim.sources]
    return max(float(t[np.flatnonzero(a > OVER * a.max())[-1]]) for a in sizes)


def _judged(sim, freqs, others) -> tuple:
    """How good the S-parameters of one driven port are with the rest of the record added.

    Args:
        others: ``(2, n, nf)`` how much they differ with two other fits (:func:`openem.ports.foretold`).

    Returns:
        ``(error, sure, where)``: the largest error, the frequency from which on it is below
        :data:`TRUNCATION_NOTE`, NaN if it is not at the highest, and the lowest and the highest frequency of
        a resonance further up, where the pulse is strong and the error larger again. This does not move the
        second. That frequency holds within a factor of
        about 2 where the end of the record shows what still rings. A load that discharges more slowly than
        that makes it too high: behind 50 ohm in a band from 1 MHz to 10 GHz it is 100 MHz with 10 nF and 34
        MHz with 100 uH, where S is good from 4.6 MHz and 1.2 MHz on. The error is an estimate
        and not a bound: a microstrip transition from 0.1 GHz on is off by 6.3e-4 there and it says 3.0e-4. A
        run that ends before its pulse does tells nothing: an error of 1 or more."""
    share = pulse_share(sim.sources[0].source_time, freqs)
    error = np.hypot(2.0 * np.max(np.abs(others), axis=(0, 1)), _core.ROUNDING / share)
    if _over(sim) > float(sim.run_time) - 3.0 * float(sim.dt):
        error = np.maximum(error, 1.0)
    good = error <= TRUNCATION_NOTE
    low = (share < WEAK) | (freqs < np.min(freqs[good], initial=np.inf))
    edge = np.max(freqs[~good & low], initial=0.0)
    above = freqs[freqs > edge]
    known = above.size > 0 and (edge > 0.0 or bool(good.all()))
    return (float(error.max()), float(above.min()) if known else float("nan"),
            _off_between(freqs, np.where(low, 0.0, error)))


def _rung_down(sim, t, v, v_step, t_half, v_bar, pulses, driven, freqs, r) -> tuple:
    """The transforms of port voltages with what a record that ends too soon does not have.

    Only where the pulse is :data:`WEAK` at a frequency. It comes from :func:`openem.ports.foretold`.

    Args:
        t, v, v_step, t_half, v_bar: As :func:`_record` returns them.
        pulses: ``(ndriven, nf)`` transforms of the source voltages.
        driven: The places of the driven ports among those of ``v``.

    Returns:
        ``(v_bar, errors, sure, where)``: the estimated error of the S-parameters for every driven port,
        and the two others of :func:`_judged`, NaN and empty where the pulse is strong.
    """
    if not _weak(sim.sources[0].source_time, freqs):
        return v_bar, [_core.truncation_error(v_step, t_half, hat, freqs, r, j, _over(sim))
                       for hat, j in zip(pulses, driven)], [float("nan")] * len(driven), [()] * len(driven)
    lack = _rest_of_volts(sim, t, v, v_step, t_half, freqs)
    scales = [2.0 * np.sqrt(r[j] / r)[:, None] / np.abs(hat) for hat, j in zip(pulses, driven)]
    errors, sure, where = zip(*(_judged(sim, freqs, lack[1:] * s) for s in scales))
    return v_bar + lack[0], list(errors), list(sure), list(where)


def _rest_of_volts(sim, t, v, v_step, t_half, freqs) -> np.ndarray:
    """``(3, nport, nf)``: what the transforms of port voltages lack because the run ended, and by how much
    two other fits differ from it. A record that is too short for a fit gives 0 and the most that its end
    lets expect."""
    dt = float(sim.dt)
    try:
        rate, size, offset, others = _core.foretold(v, t, dt, freqs, _over(sim), float(freqs.max()),
                                                    _balanced(sim, freqs))
    except (ValueError, np.linalg.LinAlgError):
        most = np.stack([_core.truncation_errors(x, t_half, freqs, np.ones((1, 1)), stretches=1)
                         for x in v_step])
        return np.stack([0 * most, most, most])
    return np.concatenate([(_core.rest(rate, size, float(t[-1]), dt, freqs) + offset)[None], others])


def _balanced(sim, freqs) -> bool:
    """Whether all the pulses of a run have next to nothing at 0 Hz, compared with the least that they have at
    ``freqs``. What they are is taken from their spectra, so a pulse of the user's own counts as well.

    The sum of every record at a port is zero then. What is read there is a finite multiple of the pulse at
    every frequency, 0 Hz included: no more comes back from a passive structure than went in. Nor does a
    static field stay behind, which would have no finite sum. A piece of metal that nothing grounds keeps the
    charge that the sources bring on it, and a closed loop without loss the flux: both are integrals of the
    pulse over time, zero. What an absorbing layer does at 0 Hz does not matter: it may send all of it
    back."""
    pulses = [s.source_time for s in sim.sources]
    return all(pulse_share(p, np.zeros(1))[0] < 1e-3 * pulse_share(p, freqs).min() for p in pulses)


def _tail(v: np.ndarray) -> float:
    """Largest port voltage over the last 2 % of a record over the largest of the whole record."""
    ntail = max(2, v.shape[1] // 50)
    peak = float(np.max(np.abs(v)))
    return float(np.max(np.abs(v[:, -ntail:]))) / peak if peak > 0 else 0.0


def _collect_waves(ports, freqs, sim_data: dict) -> PortData:
    """:func:`collect` where some of the ports are wave ports.

    Every port has a wave that enters the structure and one that leaves it, both as amplitudes
    whose square is a power: a mode amplitude, or what voltage and source of a lumped port
    amount to (``V / sqrt(2 R)`` leaves it, ``Vs / sqrt(8 R)`` enters). Where every port was driven
    the matrix is the one that takes all the entering waves of all runs to the leaving ones, so
    what an absorber behind a port sends back counts as the wave entering there that it is.
    """
    nf, n = freqs.size, len(ports)
    names = [p.name for p in ports]
    first = next(iter(sim_data.values()))
    lumped = [k for k, p in enumerate(ports) if not isinstance(p, WavePort)]
    guides = [k for k in range(n) if k not in lumped]
    r = np.array([float(ports[k].impedance) for k in lumped])
    out = PortData(ports=ports, freqs=freqs, s=np.full((nf, n, n), np.nan, dtype=np.complex128))
    for k in guides:
        line = _waves.line_impedance(first, ports[k])
        if line is not None:
            out.line[names[k]] = line
        loss = _waves.attenuation(first, ports[k])
        if loss is not None:
            out.loss[names[k]] = loss
    enter, leave = (np.zeros((3, nf, n, len(sim_data)), dtype=np.complex128) for _ in range(2))
    volts, ring = {}, {}
    faint = [_weak(data.simulation.sources[0].source_time, freqs) for data in sim_data.values()]
    stops = [] if all(faint) else _waves.cutoffs(first, [ports[k] for k in guides])
    for run, (name, data) in enumerate(sim_data.items()):
        j, sim = names.index(name), data.simulation
        by_wave, weak = j in guides, faint[run]
        for k in guides:
            # where the pulse is weak the three sums are one, and the rest of the record is added to it
            found = np.stack(_waves.waves(data, ports[k])) if weak else _waves.sums(data, ports[k], stops)
            enter[..., k, run], leave[..., k, run] = np.moveaxis(np.broadcast_to(found, (3, 2, nf)), 1, 0)
        tails, errors = zip(_waves.ringing(data, [ports[k] for k in guides], _width(sim)))
        flux = _waves.power_name(ports[guides[0]].name)
        out.decayed[name] = bool(data[flux].flux.size < _nominal_samples(sim, flux))
        lack = np.zeros((3, 2, n, nf), dtype=np.complex128)        # what the waves that enter and leave lack
        if weak:
            lack[:, :, guides] = _waves.rest(data, [ports[k] for k in guides], freqs, _over(sim),
                                             _balanced(sim, freqs))
        if lumped:
            record = _record(data, [ports[k] for k in lumped], freqs, name)
            t, v, t_half, v_step, v_bar, t_source = record
            pulse = next(s for s in sim.sources if s.name == (
                _waves.source_name(name) if by_wave else _core.source_name(name)))
            vs = np.real(np.asarray(pulse.source_time.amp_time(t_source))).astype(np.float64)
            per_volt = _core.transform(vs, t_source, freqs)[None, :]
            found = v_bar if weak else _sums(record, float(sim.dt), freqs, stops)
            found = np.broadcast_to(found, (3, *v_bar.shape))
            if weak:
                more = _rest_of_volts(sim, t, v, v_step, t_half, freqs)
                lack[:, 1, lumped] = more / per_volt / np.sqrt(2.0 * r)[:, None]
                found = found + more[0]
            volts[name] = found / per_volt
            leave[:, :, lumped, run] = np.swapaxes(volts[name] / np.sqrt(2.0 * r)[:, None], 1, 2)
            tails += (_tail(v),)
            if not by_wave:
                enter[:, :, j, run] = 1.0 / np.sqrt(8.0 * r[lumped.index(j)])
                leave[:, :, j, run] -= enter[:, :, j, run]
                out.voltage_time[name] = (t, v)
        if weak:
            enter[:, :, guides, run] += lack[0, 0, guides].T
            leave[:, :, guides, run] += lack[0, 1, guides].T
            fed = enter[0, :, j, run]
            others = (lack[1:, 1] - leave[0, :, :, run].T / fed * lack[1:, 0, j:j + 1]) / fed
            out.truncation[name], out.sure[name], out.where[name] = _judged(sim, freqs, others)
        out.tail[name], ring[name] = max(tails), max(errors)
        out.sim_data[name] = data
    s = np.full((3, nf, n, n), np.nan, dtype=np.complex128)
    if set(sim_data) == set(names):
        s[:] = np.linalg.solve(np.swapaxes(enter, 2, 3), np.swapaxes(leave, 2, 3)).swapaxes(2, 3)
    else:
        for run, name in enumerate(sim_data):
            j = names.index(name)
            s[:, :, :, j] = leave[:, :, :, run] / enter[:, :, j, run][:, :, None]
    faded, _ = _waves.settled(s)
    taken = np.where(faded, 2, 0), np.arange(nf)
    out.s = s[taken]
    for run, name in enumerate(sim_data):
        j = names.index(name)
        if name not in out.truncation:
            *most, left = _waves.after(sim_data[name], [ports[k] for k in guides], stops)
            apart = _waves.settled(s[..., j], after=most)[1]
            apart = np.where(faded, apart, np.maximum(apart, left * ring[name]))
            out.truncation[name], out.where[name] = float(np.max(apart)), _off_between(freqs, apart)
        if j in guides:
            out.incident[name] = np.abs(enter[(*taken, j, run)]) ** 2
            continue
        whole, cur = (np.full((n, nf), np.nan, dtype=np.complex128) for _ in range(2))
        whole[lumped] = np.swapaxes(volts[name], 1, 2)[taken].T
        cur[lumped] = ((np.arange(r.size) == lumped.index(j))[:, None] - whole[lumped]) / r[:, None]
        out.v[name], out.i[name] = whole, cur
    return out


def _width(sim) -> float:
    """``fwidth`` of the pulse that drives ``sim``; that of its centre where it has none."""
    pulse = sim.sources[0].source_time
    return float(getattr(pulse, "fwidth", None) or getattr(pulse, "freq0", None) or 1.0 / float(sim.run_time))


def collect(ports, freqs, sim_data: dict) -> PortData:
    """Turn the ``{driven port: SimulationData}`` of port runs into a :class:`PortData`."""
    ports = list(ports)
    if any(isinstance(p, WavePort) for p in ports):
        return _collect_waves(ports, np.atleast_1d(np.asarray(freqs, dtype=np.float64)), sim_data)
    names = [p.name for p in ports]
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    r = np.array([float(p.impedance) for p in ports])
    out = PortData(ports=ports, freqs=freqs,
                   s=np.full((freqs.size, len(ports), len(ports)), np.nan, dtype=np.complex128))
    for name, data in sim_data.items():
        j = names.index(name)
        sim = data.simulation
        t, v, t_half, v_step, v_bar, t_source = _record(data, ports, freqs, name)
        vs_hat = _source_transform(sim, name, t_source, freqs)          # (nf,)
        v_bar, (error,), (sure,), (where,) = _rung_down(sim, t, v, v_step, t_half, v_bar, [vs_hat], [j],
                                                        freqs, r)
        out.s[:, :, j] = _core.s_column(v_bar, vs_hat, r, j).T
        cur = -v_bar / r[:, None]
        cur[j] = (vs_hat - v_bar[j]) / r[j]
        out.v[name] = v_bar / vs_hat[None, :]
        out.i[name] = cur / vs_hat[None, :]
        out.voltage_time[name] = (t, v)
        out.tail[name] = _tail(v)
        out.truncation[name], out.sure[name], out.where[name] = error, sure, where
        out.decayed[name] = bool(t.size < _nominal_samples(sim, _core.monitor_name(name)))
        out.sim_data[name] = data
    return out


def with_voltages(result, v):
    """A :class:`PortData` or an :class:`ActiveData` with other port voltages ``v``, in the form of
    its own ``v``, and everything that follows from them: S-parameters or active reflection, and
    currents."""
    r = result.impedances
    if isinstance(result, ActiveData):
        cur, reflection = (result.source - v) / r[:, None], result.reflection.copy()
        for k in (result.index(name) for name in result.driven if name not in result.waves):
            reflection[k] = _core.s_column(v[k:k + 1], result.source[k], r[k:k + 1], 0)[0]
        return replace(result, v=v, i=cur, reflection=reflection)
    s, cur = result.s.copy(), {}
    for name, one in v.items():
        j = result.index(name)
        s[:, :, j] = _core.s_column(one, np.ones(result.freqs.size), r, j).T
        cur[name] = ((np.arange(r.size) == j)[:, None] - one) / r[:, None]
    return replace(result, s=s, v=dict(v), i=cur)


def solve(sim, ports, freqs, drive=None, source_time=None, task_name: str = "ports",
          verbose: bool = True, run=None) -> PortData:
    """Run ``sim`` once per driven port and return the S-parameters.

    Args:
        sim: A simulation without sources, of :mod:`openem.em` or of Tidy3D.
        ports: The :class:`LumpedPort` and :class:`WavePort` objects.
        freqs: Frequencies of the S-parameters, in Hz.
        drive: Names of the ports to drive (a name or a list); by default all of them.
        source_time: The excitation pulse; by default :func:`default_source_time` of ``freqs``.
        task_name: Prefix of the working directory of each run.
        run: The function that solves one simulation, ``run(sim, task_name=..., verbose=...)``.
            The default is :func:`openem.run`.
    """
    ports = seated(sim, list(ports))
    names = [p.name for p in ports]
    todo = names if drive is None else ([drive] if isinstance(drive, str) else list(drive))
    for name in todo:
        if name not in names:
            raise ValueError(f"the driven port '{name}' is not among the ports {names}")
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    if source_time is None:
        source_time = default_source_time(freqs, library(sim), ports)
    if run is None:
        from openem.nb import backend
        run = backend.run
    datas = {}
    for name in todo:
        datas[name] = run(attach(sim, ports, drive=name, source_time=source_time, freqs=freqs),
                          task_name=f"{task_name}-{name}", verbose=verbose)
    out = collect(ports, freqs, datas)
    if verbose:
        for name, data in datas.items():
            step = max((int(m.interval) for m in data.simulation.monitors
                        if m.name in {_core.monitor_name(p.name) for p in ports}), default=1)
            if step > 1:
                print(f"[openem] port '{name}': a long run; the port voltages were recorded "
                      f"every {step} steps")
        for name in out.tail:
            sure = out.sure.get(name, float("nan"))
            for note in (truncation_note(out.truncation[name], out.decayed[name], sure,
                                         lower_band(ports, out.freqs, sure), _lasted(out, name),
                                         out.where.get(name, ())),
                         uneven_gap_note(out, name), balance_note(out, name)):
                if note:
                    print(f"[openem] port '{name}': {note}")
    return out


def collect_together(ports, freqs, data) -> ActiveData:
    """Turn the ``SimulationData`` of a run with several driven ports into an
    :class:`ActiveData`."""
    ports = list(ports)
    names = [p.name for p in ports]
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    sim = data.simulation
    have = {str(getattr(s, "name", "")) for s in sim.sources}
    driven = [n for n in names if {_core.source_name(n), _waves.source_name(n)} & have]
    if not driven:
        raise ValueError("no port of this run was driven")
    lumped = [k for k, p in enumerate(ports) if not isinstance(p, WavePort)]
    guides = [p for p in ports if isinstance(p, WavePort)]
    reflection, source, v, cur = (np.full((len(ports), freqs.size), np.nan, dtype=np.complex128)
                                  for _ in range(4))
    out = ActiveData(ports=ports, freqs=freqs, driven=driven, reflection=reflection, source=source, v=v,
                     i=cur, sim_data=data)
    tails, errors, sure, where = [], [], [], []
    taken = np.zeros(freqs.size, dtype=int), np.arange(freqs.size)          # which sum at each frequency
    settle = bool(guides) and not _weak(sim.sources[0].source_time, freqs)
    if lumped:
        r = np.array([float(ports[k].impedance) for k in lumped])
        record = _record(data, [ports[k] for k in lumped], freqs, "+".join(driven))
        t, volts, t_half, v_step, v_bar, t_source = record
        pulses = _source_transforms(sim, driven, t_source, freqs)           # (ndriven, nf)
        fed = [(hat, lumped.index(names.index(n))) for n, hat in zip(driven, pulses)
               if names.index(n) in lumped]
        if fed:
            v_bar, errors, sure, where = _rung_down(sim, t, volts, v_step, t_half, v_bar, *zip(*fed),
                                                    freqs, r)
        reference = pulses[0]
    if guides:
        waves = np.stack([_waves.waves(data, p) for p in guides], axis=1)[None]           # (1, 2, guides, nf)
    if settle:
        # the waves at every port by each of the three sums, and the largest of those that enter
        stops = _waves.cutoffs(data, guides)
        waves = np.stack([_waves.sums(data, p, stops) for p in guides], axis=2)
        there, size = [waves.reshape(3, -1, freqs.size)], [np.max(np.abs(waves[0, 0]), axis=0)]
        if lumped:
            bars = _sums(record, float(sim.dt), freqs, stops)
            there.append(bars / reference / np.sqrt(2.0 * r)[:, None])
            size += [np.abs(hat / reference) / np.sqrt(8.0 * r[j]) for hat, j in fed]
        *most, left = _waves.after(data, guides, stops)
        faded, apart = _waves.settled(np.swapaxes(np.concatenate(there, axis=1), 1, 2), np.max(size, axis=0),
                                      most)
        taken = np.where(faded, 2, 0), taken[1]
    if lumped:
        v_bar = np.swapaxes(bars, 1, 2)[taken].T if settle else v_bar
        source[lumped] = 0.0
        amps = -v_bar / r[:, None]
        for name, vs_hat in zip(driven, pulses):
            if (k := names.index(name)) not in lumped:
                continue
            j = lumped.index(k)
            reflection[k] = _core.s_column(v_bar[j:j + 1], vs_hat, r[j:j + 1], 0)[0]
            amps[j] = (vs_hat - v_bar[j]) / r[j]
            source[k] = vs_hat / reference
        v[lumped], cur[lumped] = v_bar / reference[None, :], amps / reference[None, :]
        out.voltage_time = (t, volts)
        tails.append(_tail(volts))
        out.decayed = bool(t.size < _nominal_samples(sim, _core.monitor_name(names[lumped[0]])))
    if guides:
        # the data are those for the first source being 1 but for the phase of its carrier, see _delayed
        phase = np.exp(1j * float(getattr(sim.sources[0].source_time, "phase", 0.0)))
        both = np.moveaxis(np.moveaxis(waves, 3, 1)[taken], 0, 2)                           # (2, guides, nf)
        tail, error = _waves.ringing(data, guides, _width(sim))
        tails.append(tail)
        if not settle:
            lack = _waves.rest(data, guides, freqs, _over(sim), _balanced(sim, freqs))
            both = both + lack[0]
            for k in (k for k, p in enumerate(guides) if p.name in driven):
                inward, back = both[:, k]
                others = (lack[1:, 1, k] - back / inward * lack[1:, 0, k])[:, None] / inward
                for found, one in zip((errors, sure, where), _judged(sim, freqs, others)):
                    found.append(one)
        else:
            errors.append(error)
            apart = np.where(faded, apart, np.maximum(apart, left * max(errors)))
            errors, where = [float(np.max(apart))], [_off_between(freqs, apart)]
        for k, p in enumerate(guides):
            out.waves[p.name] = both[:, k] * phase
            if p.name in driven:
                reflection[names.index(p.name)] = out.waves[p.name][1] / out.waves[p.name][0]
        record = _waves.power_name(guides[0].name)
        out.decayed = bool(data[record].flux.size < _nominal_samples(sim, record))
    out.tail, out.truncation = max(tails), max(errors)
    out.sure = float(np.max(sure)) if sure else float("nan")
    ends = [f for both in where for f in both]
    out.where = (min(ends), max(ends)) if ends else ()
    return out


def solve_together(sim, ports, freqs, drive=None, delays: dict | None = None, source_time=None,
                   task_name: str = "ports", verbose: bool = True, run=None,
                   feeds: dict | None = None) -> ActiveData:
    """Run ``sim`` once with several ports driven at the same time.

    This is how the elements of an antenna array are fed. By linearity the fields are the sum of
    those of the runs of :func:`solve` with one port driven at a time; one run instead of one
    per port is what makes a large array affordable.

    Lumped ports and wave ports may be driven in the same run. The source of a lumped port is a voltage, and
    ``1`` is 1 V, which can give ``1 / (8 R)`` watts. That of a wave port is a wave of its mode, and ``1`` is
    about 1 W. For the same power from both, feed a lumped port with ``sqrt(8 R)`` and a wave port with 1.

    The source of a wave port lies :data:`openem.waveports.SOURCE_BEHIND` cells behind its plane, and its
    feed and its delay are those of the wave there. Up to the plane the wave lags by the phase of its mode
    over these cells, alike at ports with the same guide and the same cells. What did arrive at the plane is
    :meth:`ActiveData.entering`, which reflections and powers refer to. With a feed of 1 the transverse E of
    the mode points along a positive axis where it is largest; in places of the same size, such as the two
    sides of a cable, that is so in the one with the lowest coordinates.

    Args:
        sim: A simulation without sources, of :mod:`openem.em` or of Tidy3D.
        ports: The :class:`LumpedPort` and :class:`WavePort` objects.
        freqs: Frequencies of the port quantities, in Hz.
        drive: Names of the ports to drive; by default all of them. The others are terminated.
        delays: ``{port name: seconds}`` by which a port starts later than the others. Delays
            that grow in proportion to the position of the elements along a direction steer the
            beam of an array, at every frequency at once.
        feeds: ``{port name: complex}``, the source of a port against that of the others, the same at every
            frequency; the angle is a lead. ``{"x": 1, "y": -1j}`` feeds two crossed antennas a
            quarter of a period apart. A band wider than about 1 to 2.5 allows no angle other than 0 and 180
            degrees, and is refused.
        source_time: The excitation pulse; by default :func:`default_source_time` of ``freqs``.
        task_name: Prefix of the working directory of the run.
        run: The function that solves one simulation, ``run(sim, task_name=..., verbose=...)``.
            The default is :func:`openem.run`.
    """
    ports = seated(sim, list(ports))
    names = [p.name for p in ports]
    todo = names if drive is None else ([drive] if isinstance(drive, str) else list(drive))
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    if source_time is None:
        source_time = default_source_time(freqs, library(sim), ports)
    if run is None:
        from openem.nb import backend
        run = backend.run
    data = run(attach(sim, ports, drive=todo, source_time=source_time, delays=delays, feeds=feeds,
                      freqs=freqs), task_name=f"{task_name}-together", verbose=verbose)
    out = collect_together(ports, freqs, data)
    note = truncation_note(out.truncation, out.decayed, out.sure, lower_band(ports, out.freqs, out.sure),
                           _lasted(out, out.driven[0]), out.where) if verbose else None
    if note:
        print(f"[openem] ports {', '.join(out.driven)}: {note}")
    for name in out.driven if verbose else ():
        if note := uneven_gap_note(out, name):
            print(f"[openem] port '{name}': {note}")
    return out
