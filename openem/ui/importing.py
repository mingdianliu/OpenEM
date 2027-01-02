# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A project of another program, sent to the chat page with the files that go with it.

The conversion (:mod:`openem.migrate`) runs in a process of its own (:mod:`openem.ui.apart`)."""

from __future__ import annotations

import base64
import binascii
import os
import tempfile
from pathlib import Path

from openem.migrate.hfss_design import given
from openem.ui import apart

__all__ = ["MAX_BYTES", "SECONDS", "ImportFailed", "convert", "received"]

MAX_BYTES = 48 << 20       # of a request with the files of a project
SECONDS = 300.0            # longest a conversion may take


class ImportFailed(ValueError):
    """A request, or a project, that cannot be read."""


def received(body: dict) -> tuple[dict, dict]:
    """``(files, options)`` of a request: the files by name, as text or as bytes, and the arguments of
    :func:`openem.migrate.read`. Nothing of a name but its last part counts."""
    files = {}
    for one in body.get("files") or []:
        one = one if isinstance(one, dict) else {}
        name, text, data = one.get("name"), one.get("text"), one.get("data")
        if not isinstance(name, str) or isinstance(text, str) == isinstance(data, str):
            raise ImportFailed("a file has a name, and a text or data in base64")
        name = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
        if name in ("", ".", "..") or "\0" in name or len(name.encode()) > 200:
            raise ImportFailed("a file has a name that cannot be used")
        if name in files:
            raise ImportFailed(f"two files have the name {name}")
        try:
            files[name] = text if data is None else base64.b64decode(data, validate=True)
        except (ValueError, binascii.Error):
            raise ImportFailed(f"the data of {name} is not in base64") from None
    if not files:
        raise ImportFailed("there is no file to import")
    options = {"partial": bool(body.get("partial"))}
    try:
        options["study"] = int(body.get("study", 1))
        band = [float(v) for v in body.get("band_ghz") or []]
    except (TypeError, ValueError):
        raise ImportFailed("the study is a whole number, and the band is two or three numbers") from None
    design, rows = body.get("design") or "", body.get("materials") or ""
    if not isinstance(design, str) or not isinstance(rows, str):
        raise ImportFailed("the design is a name, and the materials are a text such as FR408=3.7,0.012")
    try:
        materials = given(row for row in rows.replace("\n", ";").split(";") if row.strip())
    except ValueError as e:
        raise ImportFailed(str(e)) from None
    options.update({k: v for k, v in (("design", design.strip()), ("materials", materials)) if v})
    if options["study"] < 1 or len(band) not in (0, 2, 3) or any(not v > 0 for v in band) or band[1:2] < band[:1]:
        raise ImportFailed("the study counts from 1, and the band is the lowest and the highest frequency in GHz "
                           "and, if wanted, how many")
    if band:
        options["band"] = [band[0] * 1e9, band[1] * 1e9, *(int(n) for n in band[2:])]
    return files, options


def convert(files: dict, options: dict, seconds: float = SECONDS) -> dict:
    """``{"description", "report"}`` of a project, with the report as Markdown. Without a description, its
    ``"error"`` says why there is none."""
    with tempfile.TemporaryDirectory(prefix="openem-import-") as folder:
        for name, content in files.items():
            data = content if isinstance(content, bytes) else content.encode("utf-8")
            (Path(folder) / name).write_bytes(data)
        try:
            return apart.call("openem.ui.importing:_read", seconds, folder=folder, options=options)
        except apart.Stopped as e:
            raise ImportFailed(f"the conversion {e}") from None


def _read(folder: str, options: dict) -> dict:
    from openem import migrate
    from openem.migrate.files import sort_out

    out = {"description": None, "report": "", "error": None}
    try:
        project, shapes = sort_out(sorted(Path(folder).iterdir()))
        made = migrate.read(project, shapes=shapes, **options)
        out.update(description=made.description, report=made.report.markdown())
    except migrate.NotSupported as e:
        out.update(report=e.report.markdown(), error="it has features that OpenEM cannot take over. "
                   "The rest comes in with \"Leave out what is not supported\"")
    except (ValueError, NotImplementedError, ImportError, OSError) as e:
        out["error"] = str(e).replace(folder + os.sep, "")
    return out
