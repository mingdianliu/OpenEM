# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What the files that come with a project are to it."""

from __future__ import annotations

import re
from pathlib import Path

from . import mph

#: Endings of files that hold bodies, and of those that hold a geometry of COMSOL or its mesh as text.
BODIES, TEXT = (".step", ".stp", ".mphbin"), (".mphtxt",)


def sort_out(paths) -> tuple:
    """``(project, shapes)`` from the files of one project, as :func:`openem.migrate.read` takes them.

    The project is the one file that is neither a geometry nor a mesh. A mesh is the finished geometry. A STEP
    file, or a geometry file of COMSOL (``.mphbin``), is what one feature leaves if it has the name of that
    feature (``imp1.step``), the file that the project imports if the project names it, and the finished
    geometry otherwise."""
    paths = [Path(p) for p in paths]
    projects = [p for p in paths if p.suffix.lower() not in BODIES + TEXT]
    if len(projects) != 1:
        raise ValueError(f"{'no' if not projects else 'more than one'} project among the files"
                         + (": " + ", ".join(p.name for p in projects) if projects else
                            ": it takes the one that the other program saves, besides the geometry"))
    project, shapes, whole = projects[0], {}, []
    text = (mph.text(project) if project.suffix.lower() == ".mph" else
            project.read_text(encoding="utf-8", errors="replace"))
    for p in paths:
        if p == project:
            continue
        if p.suffix.lower() in BODIES and re.search(rf'"{re.escape(p.stem)}"', text):
            shapes[p.stem] = str(p)
            continue
        if p.name in text and p.parent == project.parent:        # the importer finds it beside the project
            continue
        whole.append(p)
    if len(whole) > 1:
        raise ValueError("each of these would be the whole geometry: " + ", ".join(p.name for p in whole)
                         + ". Give a file the name of the feature whose body it holds, such as imp1.step")
    if whole:
        shapes["geometry"] = str(whole[0])
    return project, shapes
