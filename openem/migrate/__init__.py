# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Projects of other programs as OpenEM descriptions.

    from openem import migrate
    out = migrate.read("model.java")     # COMSOL: "Save as > Model File for Java"
    out.description                      # what openem.spec.build takes
    print(out.report)                    # what became of every feature

or ``python -m openem.migrate model.java -o model.json``. The file is data: it is read and never run. Nothing
is dropped in silence. A feature that OpenEM cannot take over is an error, which names all of them, unless
``partial=True`` asks for a description without them.

A study over frequencies becomes a run that is driven through the ports, and a study for eigenfrequencies one
that asks for the resonances, which the ports only load.

A project does not hold the bodies that it imports or takes from a library, and some features are not drawn
here, such as a sweep or a helix. ``shapes`` brings them as STEP files, one for what a feature leaves or one for
the whole finished geometry. An imported file is also looked for beside the project, under its own name.

The whole geometry can also come as the mesh that COMSOL exports as text (``.mphtxt``). Any COMSOL writes that
file, it holds COMSOL's own numbers of the faces and, if exported with them, the selections, and it needs no Gmsh.

Finding faces and domains otherwise takes Gmsh (``pip install gmsh``).

:func:`openem.migrate.files.sort_out` tells what each of the files of a project is to it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .report import NotSupported, Report

__all__ = ["Migrated", "NotSupported", "Report", "read"]


@dataclass
class Migrated:
    """A description, and the report on how it came about."""
    description: dict
    report: Report


def read(path, study: int = 1, partial: bool = False, band=None, numbers=None,
         shapes=None) -> Migrated:
    """Read a project. ``study`` counts the solutions that a COMSOL file works out, from 1: what it changes in
    its model after the first belongs to the next. ``band``: ``(low, high)`` or ``(low, high, points)`` in Hz,
    for a project that does not say its frequencies, or to use others. ``numbers``: a list of the faces and
    domains by COMSOL's own numbers, which ``comsol_numbers.java`` beside this file writes there; without it
    they are found by a rule. ``shapes``: STEP files by the tag of a feature of the geometry, each with
    what that feature leaves, for bodies that the project does not hold (imported ones, parts of a library) or
    that are not drawn here (a sweep, a helix); ``{"geometry": file}`` brings the whole finished geometry, as a
    STEP file or as the exported mesh (``.mphtxt``)."""
    path = Path(path)
    kind = path.suffix.lower()
    if kind == ".java":
        from . import comsol
        return Migrated(*comsol.read(path, study, partial, band, numbers, shapes))
    if kind == ".mph":
        raise ValueError(
            f'{path.name} is a model in COMSOL\'s own format: save it there as a "Model File for Java"'
        )
    raise ValueError(f"{path.name}: only COMSOL models saved as .java files can be read")
