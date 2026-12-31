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
