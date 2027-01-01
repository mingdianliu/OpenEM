# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A project of another program, sent to the chat page with the files that go with it.

The conversion (:mod:`openem.migrate`) runs in a process of its own. The CAD kernel that finds the faces of a
project works in the main thread only, keeps its state for the whole process and may take long or end with an
error of its own on a file it cannot read, and a server has to outlive that."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

__all__ = ["MAX_BYTES", "SECONDS", "ImportFailed", "convert", "received"]

MAX_BYTES = 48 << 20       # of a request with the files of a project
SECONDS = 300.0            # longest a conversion may take


class ImportFailed(ValueError):
    """A request, or a project, that cannot be read."""


def received(body: dict) -> tuple[dict, dict]:
    """``(files, options)`` of a request: the files by name, and the arguments of
    :func:`openem.migrate.read`. Nothing of a name but its last part counts."""
    files = {}
    for one in body.get("files") or []:
        name, text = (one.get("name"), one.get("text")) if isinstance(one, dict) else (None, None)
        if not isinstance(name, str) or not isinstance(text, str):
            raise ImportFailed("a file has a name and a text")
        name = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
        if name in ("", ".", "..") or "\0" in name or len(name.encode()) > 200:
            raise ImportFailed("a file has a name that cannot be used")
        if name in files:
            raise ImportFailed(f"two files have the name {name}")
        files[name] = text
    if not files:
        raise ImportFailed("there is no file to import")
    options = {"partial": bool(body.get("partial"))}
    try:
        options["study"] = int(body.get("study", 1))
        band = [float(v) for v in body.get("band_ghz") or []]
    except (TypeError, ValueError):
        raise ImportFailed("the study is a whole number, and the band is two or three numbers") from None
    if options["study"] < 1 or len(band) not in (0, 2, 3) or any(not v > 0 for v in band) or band[1:2] < band[:1]:
        raise ImportFailed("the study counts from 1, and the band is the lowest and the highest frequency in GHz "
                           "and, if wanted, how many")
    if band:
        options["band"] = [band[0] * 1e9, band[1] * 1e9, *(int(n) for n in band[2:])]
    return files, options


def convert(files: dict, options: dict, seconds: float = SECONDS) -> dict:
    """``{"description", "report"}`` of a project, with the report as Markdown. Without a description, its
    ``"error"`` says why there is none."""
    package = str(Path(__file__).resolve().parents[2])
    path = os.pathsep.join(p for p in (package, os.environ.get("PYTHONPATH")) if p)
    with tempfile.TemporaryDirectory(prefix="openem-import-") as folder:
        sent, answer = Path(folder) / "files", Path(folder) / "answer.json"
        sent.mkdir()
        for name, text in files.items():
            (sent / name).write_text(text, encoding="utf-8")
        try:
            done = subprocess.run([sys.executable, "-m", "openem.ui.importing", str(sent), str(answer),
                                   json.dumps(options)], capture_output=True, text=True, timeout=seconds,
                                  env={**os.environ, "PYTHONPATH": path}, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise ImportFailed(f"the conversion took longer than {seconds:g} s and was stopped") from None
        if not answer.is_file():
            last = (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1]
            raise ImportFailed(f"the conversion ended without a result: {last[:300]}")
        return json.loads(answer.read_text(encoding="utf-8"))


def _main(folder: str, answer: str, options: str) -> None:
    from openem import migrate
    from openem.migrate.files import sort_out

    out = {"description": None, "report": "", "error": None}
    try:
        project, shapes = sort_out(sorted(Path(folder).iterdir()))
        made = migrate.read(project, shapes=shapes, **json.loads(options))
        out.update(description=made.description, report=made.report.markdown())
    except migrate.NotSupported as e:
        out.update(report=e.report.markdown(), error="it has features that OpenEM cannot take over. "
                   "The rest comes in with \"Leave out what is not supported\"")
    except (ValueError, NotImplementedError, ImportError, OSError) as e:
        out["error"] = str(e).replace(folder + os.sep, "")
    Path(answer).write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    _main(*sys.argv[1:])
