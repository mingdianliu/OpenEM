# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What a run with finite elements will take, before it starts.

The factors of the matrix take most of the memory and of the time. For a mesh that fills a volume their size
grows with the unknowns to the power 4/3 and the work with their square in the end (A. George, SIAM J. Numer.
Anal. 10, 345 (1973)); flat structures need less, and so do small ones. The numbers below were measured, and
hold within about a factor of two: they say whether something takes seconds or hours, and whether it fits into
a GPU.
"""

from __future__ import annotations

from typing import NamedTuple


class _Machine(NamedTuple):
    """For n million unknowns ``memory + size * n ** grows`` bytes and
    ``once * n + solutions * (each + work * n ** slows)`` seconds. Where a whole band is made from them,
    ``fields * n`` bytes and, for each solution, ``small * n`` seconds more."""

    memory: float
    size: float
    grows: float
    once: float
    each: float
    work: float
    slows: float
    small: float
    fields: float


#: One H800 with cuDSS, with 15 thousand to 2.8 million unknowns
GPU = _Machine(memory=0.6e9, size=1.0e10, grows=1.15, once=5.0, each=0.3, work=1.5, slows=1.5,
               small=1.5, fields=2.5e9)
#: One core with the SuperLU of scipy, with 7 to 61 thousand unknowns
CPU = _Machine(memory=0.2e9, size=1.6e11, grows=1.5, once=0.0, each=0.0, work=7.5e3, slows=2.0,
               small=50.0, fields=2.5e9)
#: Tetrahedra that Gmsh makes in a second from curved solids, with all that is done with them; from flat ones
#: it makes several times as many
MESHED = 20_000.0
#: Solutions that a whole band takes at most, if nothing in it is very long or very narrow (``sweep``)
SWEEP = 15


class Cost(NamedTuple):
    """Attributes:
        cells, unknowns: Tetrahedra and unknowns.
        solutions: How many solutions.
        memory: Bytes: of the GPU, or of the machine without one.
        mesh: Seconds for the mesh.
        seconds: Seconds for the mesh and all solutions together.
    """

    cells: int
    unknowns: int
    solutions: int
    memory: float
    mesh: float
    seconds: float


def cost(cells: int, unknowns: int, solutions: int, gpu: bool = True, mesh: float = 0.0,
         band: bool = False) -> Cost:
    """The cost of ``solutions`` solutions with so many unknowns, on a mesh that takes ``mesh`` seconds.
    With ``band`` the answers at other frequencies are made from them (:mod:`openem.fem.sweep`)."""
    on, n = GPU if gpu else CPU, unknowns / 1e6
    memory = on.memory + on.size * n ** on.grows + band * on.fields * n
    return Cost(cells, unknowns, solutions, memory, mesh,
                mesh + on.once * n + solutions * (on.each + on.work * n ** on.slows + band * on.small * n))


def estimate(description, *, gpu: bool = True) -> Cost:
    """What the run of a description with ``"solver": "fem"`` takes.

    Args:
        description: A description, or what :func:`openem.spec.build` made of it.
        gpu: Whether it is solved on a GPU.
    """
    import numpy as np

    from openem import spec
    from openem.fem import mesh, solve
    built = spec.build(description) if isinstance(description, dict) else description
    sim, ports = solve._with_widths(built.sim, built.ports)
    options = {name: built.fem[name] for name in (
        "order", "density", "sizes", "max_elements", "edges", "finest") if name in built.fem}
    band = [float(built.freqs.min()), float(built.freqs.max())]
    cells, unknowns, drawn = mesh.count(sim, band, ports=ports, **options)
    shown = np.unique(np.concatenate([np.empty(0), *(np.asarray(m.freqs, float) for m in built.sim.monitors
                                                     if hasattr(m, "freqs"))]))
    asked, band = np.union1d(built.freqs, shown), False
    if "resonances" in built.spec:                 # as many factors, not solutions
        solutions = SWEEP
    elif built.ports and built.fem["sweep"] > 0:
        solutions, band = min(len(asked), SWEEP + len(shown)), True
    else:
        solutions = len(asked)
    return cost(cells, unknowns, solutions, gpu, drawn + cells / MESHED, band)
