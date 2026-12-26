# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Where the local interface keeps its work: one folder per project on this machine's disk.

    <root>/<project>/project.json        title and dates
    <root>/<project>/description.json    the simulation description as it was last written
    <root>/<project>/chat.jsonl          the conversation that set it up, one message per line
    <root>/<project>/runs/<run>/         one folder per run: status.json, the description that
                                         ran, the results, the conversation about them

Nothing leaves the machine. Deleting a project moves its folder to ``<root>/.trash``.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import threading
import time
import uuid

__all__ = ["Store", "StoreError"]

_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")


class StoreError(ValueError):
    """A project, run or file name that does not exist or is not allowed."""


def _now() -> float:
    return time.time()


class Store:
    """Projects under one root folder. Every name that reaches the disk is checked first."""

    def __init__(self, root) -> None:
        self.root = pathlib.Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # -- paths ------------------------------------------------------------------------------

    def folder(self, project: str, run: str | None = None) -> pathlib.Path:
        """The folder of a project or of one of its runs; it has to exist."""
        if not isinstance(project, str) or not _ID.match(project):
            raise StoreError(f"not a project name: {project!r}")
        path = self.root / project
        if run is not None:
            if not isinstance(run, str) or not _ID.match(run):
                raise StoreError(f"not a run name: {run!r}")
            path = path / "runs" / run
        if not path.is_dir():
            raise StoreError(f"no such {'run' if run else 'project'}: {run or project}")
        return path

    def file(self, project: str, name: str, run: str | None = None) -> pathlib.Path:
        if not isinstance(name, str) or not _NAME.match(name) or ".." in name:
            raise StoreError(f"not a file name: {name!r}")
        return self.folder(project, run) / name

    # -- reading and writing ------------------------------------------------------------------

    def read(self, project: str, name: str, run: str | None = None, default=None):
        path = self.file(project, name, run)
        if not path.exists():
            return default
        return json.loads(path.read_text())

    def write(self, project: str, name: str, obj, run: str | None = None) -> None:
        """Write JSON in one step: a reader never sees half a file."""
        path = self.file(project, name, run)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(obj, indent=1))
        os.replace(tmp, path)

    def append(self, project: str, name: str, entries, run: str | None = None) -> None:
        """Add lines to a ``.jsonl`` file."""
        path = self.file(project, name, run)
        with self._lock, open(path, "a") as fh:
            for entry in entries:
                fh.write(json.dumps(entry) + "\n")

    def lines(self, project: str, name: str, run: str | None = None) -> list:
        path = self.file(project, name, run)
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    # -- projects and runs ------------------------------------------------------------------

    def create(self, title: str = "") -> dict:
        project = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        (self.root / project / "runs").mkdir(parents=True)
        meta = {"id": project, "title": str(title).strip()[:120] or "Untitled", "created": _now(),
                "updated": _now()}
        self.write(project, "project.json", meta)
        return meta

    def meta(self, project: str) -> dict:
        meta = self.read(project, "project.json")
        if meta is None:
            raise StoreError(f"no such project: {project}")
        return meta

    def touch(self, project: str, **changes) -> dict:
        with self._lock:
            meta = self.meta(project)
            meta.update(changes, updated=_now())
            self.write(project, "project.json", meta)
        return meta

    def projects(self) -> list[dict]:
        """Every project, the one changed last first."""
        out = []
        for path in self.root.iterdir():
            if path.is_dir() and _ID.match(path.name) and (path / "project.json").exists():
                try:
                    out.append(json.loads((path / "project.json").read_text()))
                except (OSError, ValueError):
                    continue
        return sorted(out, key=lambda m: m.get("updated", 0), reverse=True)

    def delete(self, project: str) -> None:
        """Move a project to ``.trash`` under the root; nothing is erased."""
        path = self.folder(project)
        trash = self.root / ".trash"
        trash.mkdir(exist_ok=True)
        os.replace(path, trash / f"{project}-{uuid.uuid4().hex[:6]}")

    def new_run(self, project: str) -> str:
        with self._lock:
            runs = self.folder(project) / "runs"
            runs.mkdir(exist_ok=True)
            n = 1 + sum(1 for p in runs.iterdir() if p.is_dir())
            while (runs / f"run-{n:03d}").exists():
                n += 1
            run = f"run-{n:03d}"
            (runs / run).mkdir()
        self.write(project, "status.json", {"state": "queued", "queued": _now()}, run=run)
        return run

    def runs(self, project: str) -> list[dict]:
        """The status of every run of a project, the newest first."""
        runs = self.folder(project) / "runs"
        out = []
        for path in sorted(runs.iterdir(), reverse=True) if runs.is_dir() else []:
            if path.is_dir() and _ID.match(path.name):
                status = self.read(project, "status.json", run=path.name, default={})
                out.append({"run": path.name, **status})
        return out
