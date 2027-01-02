# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Projects of other programs as OpenEM descriptions.

    from openem import migrate
    out = migrate.read("model.mph")      # COMSOL: a model as version 6.3 or later saves it
    out = migrate.read("model.java")     # COMSOL: "Save as > Model File for Java"
    out = migrate.read("design.py")      # HFSS: a PyAEDT script that draws and sets up a design
    out = migrate.read("project.aedt")   # HFSS: a project; see openem.migrate.aedt for what it may hold
    out.description                      # what openem.spec.build takes
    print(out.report)                    # what became of every feature

or ``python -m openem.migrate model.mph -o model.json``. The file is data: it is read and never run. Nothing
is dropped in silence. A feature that OpenEM cannot take over is an error, which names all of them, unless
``partial=True`` asks for a description without them.

A study over frequencies becomes a run that is driven through the ports, and a study for eigenfrequencies one
that asks for the resonances, which the ports only load.

An ``.mph`` file holds the finished geometry too. The other files do not hold the bodies that a project
imports or takes from a library, and some features are not drawn here. ``shapes`` brings them, one file for
what a feature leaves or one for the whole finished geometry, in COMSOL's own format (``.mphbin``, or
``.mphtxt`` as text) or as STEP files. An imported file is also looked for beside the project, under its own
name.

Any COMSOL exports the whole finished geometry in its own format. That file has the exact surfaces and
COMSOL's own numbers of the domains and faces, and says nothing of its unit, which is the one of the geometry
in the project. The mesh that COMSOL exports as text (``.mphtxt``) will do too: it has the same numbers and,
if exported with them, the selections, and takes no Gmsh, but bent surfaces are as fine as the mesh.

Finding faces and domains otherwise takes Gmsh (``pip install gmsh``).

:func:`openem.migrate.files.sort_out` tells what each of the files of a project is to it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .report import NotSupported, Report

__all__ = ["Migrated", "NotSupported", "Report", "read"]


#: The work of a run, in cells times time steps, up to which a small model gets finer cells than usual: a
#: minute or two on a large graphics card.
MOST_WORK = 3e11


@dataclass
class Migrated:
    """A description, and the report on how it came about."""
    description: dict
    report: Report


def read(path, study: int = 1, partial: bool = False, band=None, numbers=None,
         shapes=None, materials=None, design=None, work: float = MOST_WORK) -> Migrated:
    """Read a project. ``study`` counts the solutions that a COMSOL file works out, from 1: what it changes in
    its model after the first belongs to the next. ``band``: ``(low, high)`` or ``(low, high, points)`` in Hz,
    for a project that does not say its frequencies, or to use others. ``numbers``: a list of the faces and
    domains by COMSOL's own numbers, which ``comsol_numbers.java`` beside this file writes there; without it
    they are found by a rule. ``shapes``: files by the tag of a feature of the geometry, each with what that
    feature leaves, for bodies that the project does not hold (imported ones, parts of a library) or that are
    not drawn here; ``{"geometry": file}`` brings the whole finished geometry. ``work``: the cells times time
    steps that the runs of the model may take for the sake of finer cells than usual, where it is small; 0
    leaves the usual ones.

    Of an HFSS design ``study`` counts the solution setups, and ``materials`` gives the properties of
    materials that it only names, as ``{"FR408": {"permittivity": 3.7, "loss_tangent": 0.012}}``.
    ``design`` is the name of the one that is meant where a project has several."""
    path = Path(path)
    kind = path.suffix.lower()
    if design is not None and kind not in (".aedt", ".aedtz"):
        raise ValueError("only an HFSS project has designs to choose from")
    if materials and kind in (".java", ".mph"):
        raise ValueError("materials are given by hand for HFSS designs, a COMSOL model holds its own")
    if kind in (".java", ".mph"):
        from . import comsol
        return Migrated(*comsol.read(path, study, partial, band, numbers, shapes, work))
    if kind in (".aedt", ".aedtz"):
        from . import aedt, hfss
        if numbers is not None or shapes:
            raise ValueError("lists of numbers and files with shapes are for COMSOL models")
        report = Report()
        found = aedt.read(path, report, design)
        return Migrated(*hfss.convert(found, report, study, partial, band, materials, work))
    if kind == ".py":
        from . import hfss, pyaedt
        from .script import ScriptError
        if numbers is not None or shapes:
            raise ValueError("lists of numbers and files with shapes are for COMSOL models")
        report = Report()
        try:
            design = pyaedt.read(path, report)
        except ScriptError as e:
            if report.missing:
                report.refused("the rest was not read", str(e))
                raise NotSupported(report) from None
            raise
        return Migrated(*hfss.convert(design, report, study, partial, band, materials, work))
    raise ValueError(f"{path.name}: only COMSOL models (.mph, or .java files), PyAEDT scripts (.py) and HFSS "
                     "projects (.aedt, .aedtz) can be read")
