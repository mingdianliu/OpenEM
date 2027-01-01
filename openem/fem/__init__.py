# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The same simulation solved with finite elements, in the domain of frequency.

:func:`run` takes an :class:`openem.em.Simulation` (or a description) and gives the fields, fluxes,
far fields and S-parameters in the form in which :func:`openem.run` and :func:`openem.rf.solve` give
them. :func:`modes` finds resonances, and :func:`estimate` tells what a run will take.

The parts: :mod:`openem.fem.mesh` makes the mesh, which needs Gmsh; :mod:`~openem.fem.element` and
:mod:`~openem.fem.space` have the edge functions and their unknowns; :mod:`~openem.fem.assembly` adds up
the matrix, and :mod:`~openem.fem.gpu` does so on a GPU; :mod:`~openem.fem.linear` and
:mod:`~openem.fem.cudss` solve the system, on a GPU with the library cuDSS; :mod:`~openem.fem.problem`
holds the equations; :mod:`~openem.fem.fields` takes the fields out of a solution.
"""

from importlib import import_module

_IN = {"CoaxialPort": "mesh", "Modes": "solve", "estimate": "cost", "modes": "solve", "run": "solve"}
__all__ = list(_IN)


def __getattr__(name):
    """What the package offers, loaded when it is first used."""
    if name not in _IN:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{_IN[name]}"), name)
