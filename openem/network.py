# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Networks of ideal lines, lumped parts and measured or simulated blocks, without a field simulation.

    from openem.network import Network, capacitor

    net = Network()
    net.line("in", "stub", 9000, impedance=50, index=1.5)        # 9 mm, lengths in um as everywhere
    net.line("stub", "end", 5000, impedance=80, index=1.5)       # open at its end
    net.part("stub", "ground", capacitor(1e-12))
    net.line("stub", "out", 9000, impedance=50, index=1.5)
    s = net.s(freqs, {"in": 50, "out": 50})                      # (frequencies, 2, 2)

Everything that names the same node is joined there, and ``"ground"`` is the other conductor of every line.
A block is a part whose S-parameters are known, for example from :func:`openem.rf.solve` or from a Touchstone
file (:func:`read_touchstone`): that is how a discontinuity that was simulated is joined to lines too long
to simulate.

On a line there are two waves, one from each end. They and the voltages of the nodes are the unknowns; the
equations are those of the voltages at both ends and of the currents that meet at a node. This has a
solution at every length, also where the admittance of a line is infinite (half a wavelength).

S-parameters and impedances follow the engineering convention ``exp(+j 2 pi f t)``, as in :mod:`openem.rf`.

Refused are a port on a node that does not exist, a line of negative length, a block whose S-parameters do
not fit its nodes and frequencies, and frequencies at which a block is not known: nothing is interpolated.
The impedances of ports and of blocks are real numbers. Lines that couple to each other are not in here; they
can come in as a block.
"""

from __future__ import annotations

import pathlib
import re

import numpy as np

#: Speed of light in um/s.
C_0 = 299792458e6

GROUND = "ground"

#: Frequency units of Touchstone files, and a pair of their numbers as a complex number, by the format
UNITS = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}
FORMATS = {"ri": lambda a, b: a + 1j * b,
           "ma": lambda a, b: a * np.exp(1j * np.radians(b)),
           "db": lambda a, b: 10 ** (a / 20) * np.exp(1j * np.radians(b))}


def _at(value, freqs: np.ndarray) -> np.ndarray:
    """A number, one per frequency, or a function of the frequency: one per frequency."""
    return np.broadcast_to(np.asarray(value(freqs) if callable(value) else value, complex), freqs.shape)


def resistor(ohm: float):
    """The impedance of a resistor."""
    return lambda f: np.full(np.shape(f), ohm, complex)


def inductor(henry: float):
    """The impedance of an inductor."""
    return lambda f: 2j * np.pi * f * henry


def capacitor(farad: float):
    """The impedance of a capacitor."""
    return lambda f: 1 / (2j * np.pi * f * farad)


def line_constants(resistance: float, inductance: float, conductance: float, capacitance: float) -> dict:
    """The ``impedance`` and ``index`` of :meth:`Network.line` for a line with these constants, in ohm, henry,
    siemens and farad **per metre**, each a number or a function of the frequency."""
    def both(f):
        f = np.atleast_1d(np.asarray(f, float))
        r, l, g, c = (_at(x, f) for x in (resistance, inductance, conductance, capacitance))
        return r + 2j * np.pi * f * l, g + 2j * np.pi * f * c

    def impedance(f):
        z, y = both(f)
        return np.sqrt(z / y)

    def index(f):
        z, y = both(f)
        # both roots apart: each lies in the quarter plane of a wave that travels on and gets weaker
        return np.sqrt(z) * np.sqrt(y) * C_0 * 1e-6 / (2j * np.pi * np.atleast_1d(f))

    return {"impedance": impedance, "index": index}


def read_touchstone(path) -> tuple[np.ndarray, np.ndarray, float]:
    """``(freqs, s, impedance)`` of a Touchstone file of version 1 with S-parameters (``.s1p``, ``.s2p`` and
    so on), in the order in which :meth:`Network.block` takes them:
    ``net.block(["in", "out"], *read_touchstone("x.s2p"))``. The noise parameters that may follow those of a
    two-port are left out."""
    path = pathlib.Path(path)
    name = re.fullmatch(r"\.s(\d+)p", path.suffix.lower())
    if not name:
        raise ValueError(f"{path.name}: the number of ports is read from the ending of the name, .s1p, "
                         ".s2p, ...")
    n, unit, kind, form, impedance, options, numbers = int(name[1]), "ghz", "s", "ma", 50.0, False, []
    for text in path.read_text(errors="replace").splitlines():
        text = text.split("!")[0].strip().lower()
        if text.startswith("["):
            raise NotImplementedError(f"{path.name} is a Touchstone file of version 2; save it as version 1")
        if text.startswith("#") and not options:                  # only the first line of options counts
            words, options = text[1:].split(), True
            for i, word in enumerate(words):
                if word in UNITS:
                    unit = word
                elif word in FORMATS:
                    form = word
                elif word in ("s", "y", "z", "g", "h"):
                    kind = word
                elif word == "r":
                    impedance = float(words[i + 1])
        elif text and not text.startswith("#"):
            numbers.extend(float(v) for v in text.split())
    if kind != "s":
        raise NotImplementedError(f"{path.name} holds {kind.upper()}-parameters; only S-parameters are read")
    width, rows = 1 + 2 * n * n, []
    for i in range(0, len(numbers) - width + 1, width):
        if rows and numbers[i] <= rows[-1][0]:
            break                                                 # the noise parameters begin at a lower one
        rows.append(numbers[i:i + width])
    if not rows or (len(rows) * width != len(numbers) and n != 2):
        raise ValueError(f"{path.name}: {len(numbers)} numbers are not {width} for every frequency of {n} "
                         "ports")
    table = np.array(rows)
    s = FORMATS[form](table[:, 1::2], table[:, 2::2]).reshape(-1, n, n)
    # a file of two ports gives S11 S21 S12 S22, every other one goes row by row
    return table[:, 0] * UNITS[unit], s.transpose(0, 2, 1) if n == 2 else s, impedance


def renormalize(s, old, new) -> np.ndarray:
    """An S-matrix for other reference impedances.

    Args:
        s: ``(nf, nport, nport)``.
        old, new: The impedances in ohm that it refers to and that it shall refer to: a number, one
            for each port, or ``(nf, nport)``. They may be complex; the waves are then those of
            Marks and Williams, "A general waveguide circuit theory", J. Res. NIST 97, 533 (1992).
    """
    s = np.asarray(s, dtype=np.complex128)
    shape = s.shape[:2]
    old, new = (np.broadcast_to(np.asarray(z, dtype=np.complex128), shape) for z in (old, new))
    if np.any(old.real <= 0) or np.any(new.real <= 0):
        raise ValueError("a reference impedance needs a positive real part")
    # as waves of the voltage, v = V+ + V- and i = (V+ - V-) / z, at one port after the other
    unit_old, unit_new = (np.abs(z) / np.sqrt(z.real) for z in (old, new))
    waves = unit_old[:, :, None] * s / unit_old[:, None, :]
    ratio = (new / old)[:, :, None]
    one = np.eye(shape[1])
    enter = (1.0 + ratio) * one + (1.0 - ratio) * waves
    leave = (1.0 - ratio) * one + (1.0 + ratio) * waves
    waves = np.swapaxes(np.linalg.solve(np.swapaxes(enter, 1, 2), np.swapaxes(leave, 1, 2)), 1, 2)
    return waves * unit_new[:, None, :] / unit_new[:, :, None]


class Network:
    """Lines, parts and blocks between nodes, which are made by naming them."""

    def __init__(self):
        self.lines, self.parts, self.blocks = [], [], []

    def line(self, start: str, stop: str, length: float, impedance=50.0, index=1.0) -> None:
        """A line of ``length`` um from ``start`` to ``stop``. ``index`` is the speed of light over that of
        its wave; a line with losses has one with a negative imaginary part, and a complex impedance. Both may
        be functions of the frequency. A line whose end is named nowhere else is open there; one that ends on
        ``"ground"`` is shorted."""
        if length < 0:
            raise ValueError(f"a line cannot have the length {length}")
        self.lines.append((start, stop, float(length), impedance, index))

    def part(self, start: str, stop: str, impedance) -> None:
        """A lumped part between two nodes: its impedance in ohms, a number or a function of the frequency
        (:func:`resistor`, :func:`inductor`, :func:`capacitor`)."""
        self.parts.append((start, stop, impedance))

    def block(self, nodes, freqs, s, impedances=50.0) -> None:
        """Something with known S-parameters ``(frequencies, n, n)`` between ``nodes`` and the ground, for
        real reference impedances, one for all or one per node. They hold at ``freqs`` and at no others."""
        nodes, s = list(nodes), np.asarray(s, complex)
        freqs = np.atleast_1d(np.asarray(freqs, float))
        if s.shape != (freqs.size, len(nodes), len(nodes)):
            raise ValueError(f"a block between {len(nodes)} nodes at {freqs.size} frequencies has "
                             f"S-parameters of the shape {(freqs.size, len(nodes), len(nodes))}, "
                             f"not {s.shape}")
        self.blocks.append((nodes, freqs, s, np.broadcast_to(np.asarray(impedances, float), len(nodes))))

    def _nodes(self, ports) -> dict:
        names = [n for a, b, *_ in (*self.lines, *self.parts) for n in (a, b)]
        names += [n for nodes, *_ in self.blocks for n in nodes]
        for p in ports:
            if p not in names or p == GROUND:
                raise ValueError(f"there is no node {p!r} to put a port on; there are {sorted(set(names))}")
        return {n: i for i, n in enumerate(dict.fromkeys(n for n in names if n != GROUND))}

    def _solve(self, freqs: np.ndarray, ports: dict) -> tuple[dict, np.ndarray]:
        """The voltages ``(frequencies, nodes, ports)`` with a source of 1 V behind each port in turn."""
        node = self._nodes(ports)
        count, waves = len(node), 2 * len(self.lines) + sum(len(b[0]) for b in self.blocks)
        m = np.zeros((freqs.size, count + waves, count + waves), complex)
        rhs = np.zeros((count + waves, len(ports)), complex)

        def leaves(name, column, value):
            """A current out of a node, as ``value`` times an unknown."""
            if name != GROUND:
                m[:, node[name], column] += value

        def voltage(row, name, value=1.0):
            if name != GROUND:
                m[:, row, node[name]] += value

        for i, (name, ohm) in enumerate(ports.items()):
            leaves(name, node[name], 1 / ohm)
            rhs[node[name], i] = 1 / ohm
        for a, b, z in self.parts:
            y = 1 / _at(z, freqs)
            for here, there in ((a, b), (b, a)):
                if here != GROUND:
                    leaves(here, node[here], y)
                    if there != GROUND:
                        leaves(here, node[there], -y)
        at = count
        for a, b, length, z, index in self.lines:
            y, through = 1 / _at(z, freqs), np.exp(-2j * np.pi * freqs / C_0 * _at(index, freqs) * length)
            for name, mine, other in ((a, at, at + 1), (b, at + 1, at)):
                voltage(mine, name, -1.0)                          # V = the wave that starts here + the other
                m[:, mine, mine] += 1
                m[:, mine, other] += through
                leaves(name, mine, y)
                leaves(name, other, -y * through)
            at += 2
        for nodes, known, s, ohm in self.blocks:
            if known.shape != freqs.shape or not np.allclose(known, freqs, rtol=1e-9, atol=0):
                raise ValueError("a block is known at frequencies other than those asked for")
            n, root = len(nodes), np.sqrt(ohm)
            # V = (a + b) sqrt(R) and I = (a - b) / sqrt(R), with b = S a
            for i, name in enumerate(nodes):
                voltage(at + i, name, -1.0)
                for j in range(n):
                    m[:, at + i, at + j] += root[i] * ((i == j) + s[:, i, j])
                    leaves(name, at + j, ((i == j) - s[:, i, j]) / root[i])
            at += n
        return node, np.linalg.solve(m, np.broadcast_to(rhs, (freqs.size, *rhs.shape)))[:, :count]

    def s(self, freqs, ports: dict) -> np.ndarray:
        """S-parameters ``(frequencies, ports, ports)``: what leaves the port of the second index from that of
        the third. ``ports`` holds the nodes and the real impedance of the port on each."""
        freqs = np.atleast_1d(np.asarray(freqs, float))
        node, v = self._solve(freqs, ports)
        root = np.sqrt(np.array([float(r) for r in ports.values()]))
        out = 2 * v[:, [node[p] for p in ports]] * (root[None, :] / root[:, None])
        return out - np.eye(len(ports))

    def voltages(self, freqs, ports: dict) -> dict:
        """The voltage of every node, ``(frequencies, ports)``, with a source of 1 V behind the port of the
        second index and the other ports only terminated."""
        freqs = np.atleast_1d(np.asarray(freqs, float))
        node, v = self._solve(freqs, ports)
        return {name: v[:, i] for name, i in node.items()}
