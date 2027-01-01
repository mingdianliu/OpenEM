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
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

#: The objects that stand for wave ports carry names that start with this.
NAME_PREFIX = "__openem_waveport_"
#: Cells from the plane of a port to the source behind it, and to the end of the domain.
SOURCE_BEHIND = 3
ROOM = 5
#: Above this number of frequencies the modes are solved at ``SOLVED_AT`` of them and interpolated.
SOLVED_AT = 11
#: Frequencies at which the source has the profile of the mode.
SOURCE_FREQS = 3


@dataclass(frozen=True)
class WavePort:
    """A port on the cross-section of a guide.

    Attributes:
        name: Name of the port.
        center: Centre of the plane, in um.
        size: Size of the plane, in um; 0 along the guide. It has to hold the whole mode: a closed
            guide to its walls, an open one (a microstrip line) with a few times its height around.
        direction: ``"+"`` or ``"-"``, the direction along the guide that leads into the structure.
        mode_index: Which mode of the guide, counted from 0 in the order of falling effective index.
        impedance: The number a Touchstone file gives for the port, in ohms. The S-parameters do
            not depend on it: they refer to the mode of the guide.
    """

    name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    direction: str = "+"
    mode_index: int = 0
    impedance: float = 50.0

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
        if int(self.mode_index) != self.mode_index or self.mode_index < 0:
            raise ValueError(f"port '{self.name}': mode_index counts from 0, got {self.mode_index}")
        if not self.impedance > 0:
            raise ValueError(f"port '{self.name}': the impedance must be positive")

    @property
    def axis(self) -> int:
        """The axis along the guide."""
        return self.size.index(0.0)

    def as_dict(self) -> dict:
        return asdict(self)


def source_name(port_name: str) -> str:
    return f"{NAME_PREFIX}{port_name}_mode_source"


def monitor_name(port_name: str) -> str:
    return f"{NAME_PREFIX}{port_name}_modes"


def power_name(port_name: str) -> str:
    return f"{NAME_PREFIX}{port_name}_power"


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


def _behind(sim, port: WavePort) -> float:
    """Where the source of ``port`` lies along the guide, in um; refuses a port without room."""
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


def objects(sim, port: WavePort, freqs, source_time, lib) -> tuple[list, list]:
    """``(sources, monitors)`` of one port; no source where ``source_time`` is None."""
    spec = {"num_modes": int(port.mode_index) + 1}
    read = dict(spec)
    if len(freqs) > SOLVED_AT:
        read["interp_spec"] = lib.ModeInterpSpec.cheb(SOLVED_AT)
    behind = _behind(sim, port)
    sources = []
    if source_time is not None:
        center = list(port.center)
        center[port.axis] = behind
        sources.append(lib.ModeSource(
            center=tuple(center), size=port.size, direction=port.direction, source_time=source_time,
            mode_spec=lib.ModeSpec(**spec), mode_index=int(port.mode_index), num_freqs=SOURCE_FREQS,
            name=source_name(port.name)))
    inner = _inner(sim, port)
    monitors = [
        lib.ModeMonitor(center=port.center, size=port.size, freqs=tuple(float(f) for f in freqs),
                        mode_spec=lib.ModeSpec(**read), name=monitor_name(port.name)),
        lib.FluxTimeMonitor(center=inner[0], size=inner[1], interval=1,
                            name=power_name(port.name))]
    return sources, monitors


def waves(sim_data, port: WavePort) -> tuple[np.ndarray, np.ndarray]:
    """``(in, out)``: the amplitudes of the mode that enter the structure through ``port`` and leave
    it, over frequency, with ``|amplitude|^2`` in watts (those that the cells of the grid carry,
    :func:`openem.scene.guided.monitor_data`) and the time dependence ``exp(+j w t)``."""
    amps = sim_data[monitor_name(port.name)].amps
    there = {"+": "-", "-": "+"}[port.direction]
    return tuple(np.conj(np.asarray(amps.sel(direction=d, mode_index=int(port.mode_index)).values,
                                    dtype=np.complex128)) for d in (port.direction, there))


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


__all__ = ["ROOM", "SOURCE_BEHIND", "WavePort", "monitor_name", "objects", "power_name", "ringing",
           "source_name", "waves"]
