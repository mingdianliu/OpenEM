# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What an object of a simulation is, asked by the name of its class.

A simulation comes either from OpenEM's own objects (:mod:`openem.em`) or from Tidy3D's client.
Both use the same class names and fields, so the scene code asks for names and reads attributes;
it never needs a class of either library to recognize one, and it does not import Tidy3D. Where it
has to make an object (the copy of a simulation with other structures, say), it takes the class
from the library the simulation came from: :func:`library`.
"""

from __future__ import annotations

import importlib


def name_of(obj) -> str:
    """The name of the exact class of ``obj``."""
    return type(obj).__name__


def is_a(obj, *names: str) -> bool:
    """Whether the class of ``obj`` or one of its base classes has one of ``names``."""
    return any(c.__name__ in names for c in type(obj).__mro__)


def is_own(obj) -> bool:
    """Whether ``obj`` is one of OpenEM's own objects."""
    return type(obj).__module__.partition(".")[0] == "openem"


def library(obj):
    """The module whose classes ``obj`` is made of: :mod:`openem.em` or ``tidy3d``."""
    return importlib.import_module("openem.em" if is_own(obj) else "tidy3d")


def pinned_grid(sim):
    """A ``GridSpec`` that gives a copy of ``sim`` with other bodies the grid ``sim`` has.

    The lines are handed over as they are, except along an axis with uniform cells and a symmetry
    plane, which keeps its own entry. Such cells are counted from the plane outwards and the last one
    may reach beyond the domain; among lines given one by one, those outside the domain are left out,
    and the grid would lose a cell on either side. Uniform cells do not depend on the bodies.
    """
    spec = library(sim).GridSpec.from_grid(sim.grid)
    own = {name: getattr(sim.grid_spec, name) for name, sign in zip(("grid_x", "grid_y", "grid_z"),
                                                                    sim.symmetry)
           if sign and name_of(getattr(sim.grid_spec, name)) == "UniformGrid"}
    return spec.updated_copy(**own) if own else spec
