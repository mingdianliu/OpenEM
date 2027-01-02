# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The requests behind the chat page of ``openem serve``.

    GET  /api/studio                                 whether a language model is configured
    GET  /api/projects                               the projects on this machine
    POST /api/projects                {title}        a new project
    GET  /api/projects/<p>                           description, mesh preview, chat, runs
    POST /api/projects/<p>/description {description} replace the description (checked, meshed)
    POST /api/projects/<p>/solver     {solver}       the same description for "fdtd" or "fem"
    POST /api/projects/<p>/patch      {frequency_ghz, permittivity, thickness_mm, ...}
                                                     a patch antenna from the design formulas
    POST /api/projects/<p>/example    {name}         a ready-made description, see EXAMPLES
    POST /api/projects/<p>/import     {files, study, partial, band_ghz}
                                                     a project of another program (:mod:`openem.ui.importing`)
    POST /api/projects/<p>/chat       {message}      one turn of the setup chat (see below)
    POST /api/projects/<p>/delete                    move the project to the trash folder
    POST /api/projects/<p>/runs                      queue a run of the current description
    GET  /api/projects/<p>/runs/<r>                  status, and the results once it is done
    POST /api/projects/<p>/runs/<r>/chat {message}   one turn of the results chat (see below)
    POST /api/projects/<p>/runs/<r>/stop             stop a run that is waiting or running

A chat message is answered in the background. The request waits a while for the answer
(:data:`CHAT_WAIT`), since most answers come quickly; after that it returns with ``pending`` set,
and the page reads the project (or the run) again until ``pending`` is gone. This keeps a slow
model clear of the time limit that a proxy in front of the server puts on a request. An answer
that failed after the request had returned is reported as ``chat_error`` until the next message.
An import is answered in the same way, and its report becomes a part of the chat.
Either way the page is told the reason and whether the language model is to blame (``model``),
and the log of the server keeps one line with the reason.

:class:`Studio` answers them with ``(status code, JSON object)`` and knows nothing about HTTP,
which is what the tests call. Runs go through one worker thread and share the lock of the GPU
with the scene templates of the builder page. A server that has compute nodes
(:mod:`openem.ui.nodes`) hands a run to a node when it is finished sooner there, or is too
large for this machine; each of those runs waits in a thread of its own.
"""

from __future__ import annotations

import json
import queue
import re
import shutil
import sys
import threading
import time
import traceback
from collections import OrderedDict, defaultdict

from openem import spec as sp
from openem.ui import assistant, importing, studio
from openem.ui import nodes as compute
from openem.ui.store import Store, StoreError

__all__ = ["Studio"]

MAX_MESSAGE = 8000         # characters of one chat message
CHAT_WAIT = 20.0           # seconds a chat request waits for the answer before it returns
CELL_BYTES = 200           # memory of a cell of FDTD, by which the limits in cells hold for finite elements
FINER_SECONDS = 60.0       # an imported model gets finer cells than usual if it still runs in this time here
PLOT_CURVES = 4            # curves of one chart of the results chat
#: A run is not started when the disk that holds the projects has less than this left: the
#: results of a run take megabytes, and a full disk hurts everything else on the machine.
MIN_FREE_BYTES = 1_000_000_000

#: Ready-made descriptions the page can load: name -> function of :mod:`openem.antennas`.
EXAMPLES = {"line_fed_patch": "line_fed_patch"}

_ROUTES = [(re.compile(pattern + "$"), name) for pattern, name in (
    (r"/api/studio", "info"),
    (r"/api/projects", "projects"),
    (r"/api/projects/([^/]+)", "project"),
    (r"/api/projects/([^/]+)/(description|solver|patch|example|import|chat|delete|runs)", "project_action"),
    (r"/api/projects/([^/]+)/runs/([^/]+)", "run"),
    (r"/api/projects/([^/]+)/runs/([^/]+)/chat", "run_chat"),
    (r"/api/projects/([^/]+)/runs/([^/]+)/stop", "run_stop"),
)]


class _Refused(ValueError):
    """A request that cannot be served as it is; the message goes to the page."""


def _message(body: dict) -> str:
    text = body.get("message")
    if not isinstance(text, str) or not text.strip():
        raise _Refused("the message is empty")
    if len(text) > MAX_MESSAGE:
        raise _Refused(f"the message is longer than {MAX_MESSAGE} characters")
    return text.strip()


class _Turn:
    """One chat message that is being answered, or that could not be answered."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.started = time.time()
        self.steps: list = []                  # the tools that have run so far: {"name", "ok"}
        self.error: Exception | None = None
        self.done = threading.Event()

    def watched(self, handlers: dict) -> dict:
        """The tools of a chat, each noting here that it has run, for the page to show."""
        def watch(name, fn):
            def call(**kw):
                try:
                    out = fn(**kw)
                except Exception:
                    self.steps.append({"name": name, "ok": False})
                    raise
                self.steps.append({"name": name,
                                   "ok": not (isinstance(out, dict) and out.get("ok") is False)})
                return out
            return call
        return {name: watch(name, fn) for name, fn in handlers.items()}

    def shown(self) -> dict:
        """What the page shows of it: ``pending`` while it runs, ``chat_error`` when it failed."""
        if not self.done.is_set():
            return {"pending": {"text": self.text, "steps": list(self.steps),
                                "seconds": round(time.time() - self.started, 1)},
                    "chat_error": None}
        if self.error is None:
            return dict(_QUIET)
        return {"pending": None, "chat_error": {"text": self.text, **_why(self.error)}}


_QUIET = {"pending": None, "chat_error": None}


def _why(error: Exception) -> dict:
    """What the page is told of a message that could not be answered: the reason, and whether it
    lies with the language model (then it has nothing to do with the simulation or the solver)."""
    model = isinstance(error, assistant.ModelError)
    plain = model or isinstance(error, (StoreError, importing.ImportFailed))
    return {"error": str(error) if plain else f"{type(error).__name__}: {error}", "model": model}


class Studio:
    """Projects, their chats and their runs.

    Args:
        root: Folder the projects are kept in.
        model: ``model(messages, tools) -> assistant message``; by default the language model
            named by the environment (see :mod:`openem.ui.assistant`).
        gpu: Lock held while a simulation runs, shared with whatever else uses the GPU.
        runner: ``runner(description, folder, progress) -> {...}``; by default
            :func:`openem.ui.studio.run`.
        max_cells: Largest grid a run may have, absorber included; None for no limit.
        max_seconds: Longest a run may take once it has started; None for no limit. A run is
            stopped the next time it reports progress, which the numpy solver does every few
            hundred time steps and the GPU solver never does.
        chat_wait: Seconds a chat request waits for the answer before it returns with
            ``pending`` set; by default :data:`CHAT_WAIT`.
        nodes: The compute nodes of the server (:class:`openem.ui.nodes.Nodes`), or None when
            every run is solved on this machine.
    """

    def __init__(self, root, model=None, gpu: threading.Lock | None = None, runner=None,
                 max_cells: int | None = None, max_seconds: float | None = None,
                 chat_wait: float | None = None, nodes=None) -> None:
        self.store = Store(root)
        self.nodes = nodes
        self.chat_wait = CHAT_WAIT if chat_wait is None else chat_wait
        self._turns: dict = {}                 # (project,) or (project, run) -> _Turn
        self._turns_lock = threading.Lock()
        self.model = model or assistant.complete
        self.gpu = gpu or threading.Lock()
        self.runner = runner or studio.run
        self.max_cells = max_cells
        self.max_seconds = max_seconds
        self._stop: dict = {}                  # (project, run) -> Event, for waiting and running runs
        self._previews: dict = {}
        self._results: OrderedDict = OrderedDict()
        self._chat_locks: defaultdict = defaultdict(threading.Lock)
        self._importing = threading.Lock()       # one conversion at a time
        self._queue: queue.Queue = queue.Queue()
        self._recover()
        threading.Thread(target=self._loop, daemon=True).start()

    # -- entry --------------------------------------------------------------------------------

    def handle(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        for pattern, name in _ROUTES:
            m = pattern.match(path)
            if m:
                break
        else:
            return 404, {"error": "not found"}
        try:
            return 200, getattr(self, "_" + name)(method, body or {}, *m.groups())
        except StoreError as exc:
            return 404, {"error": str(exc)}
        except (sp.SpecError, importing.ImportFailed, _Refused) as exc:
            return 400, {"error": str(exc)}
        except assistant.ModelError as exc:
            return 502, _why(exc)
        except ModuleNotFoundError as exc:
            return 500, {"error": f"the Python package {exc.name!r} is not installed on this "
                                  "machine"}

    def file(self, project: str, run: str, name: str):
        """Path of a result file of a run, for download; raises StoreError when there is none."""
        path = self.store.file(project, name, run)
        if not path.is_file() or not (name.endswith(".npz") or name.startswith("result.s")):
            raise StoreError(f"no such file: {name}")
        return path

    # -- routes -------------------------------------------------------------------------------

    def _info(self, method, body):
        from openem import knobs

        cfg = assistant.settings()
        out = {"model": cfg["label"] if cfg else None, "data": str(self.store.root),
               "engine": knobs.env("ENGINE"), "max_cells": self.max_cells,
               "max_minutes": None if self.max_seconds is None else self.max_seconds / 60.0,
               "nodes": None}
        if self.nodes is not None:
            out["nodes"] = {"max_cells": self.nodes.max_cells,
                            "max_minutes": self.nodes.max_seconds / 60.0,
                            "connected": self.nodes.outlook() is not None}
        return out

    def _projects(self, method, body):
        if method == "POST":
            return {"project": self.store.create(body.get("title") or "")}
        return {"projects": self.store.projects()}

    def _project(self, method, body, project):
        return self._state(project)

    def _project_action(self, method, body, project, action):
        if method != "POST":
            raise _Refused("this address takes POST requests")
        self.store.meta(project)
        if action == "description":
            self._put(project, body.get("description"))
        elif action == "solver":
            description = self.store.read(project, "description.json")
            if description is None:
                raise _Refused("there is no simulation yet")
            left = self._other_solver(project, description, str(body.get("solver")))
            return {**self._state(project), "left_out": left}
        elif action == "patch":
            from openem import antennas

            try:
                made = antennas.patch_antenna(
                    float(body["frequency_ghz"]) * 1e9, float(body["permittivity"]),
                    float(body["thickness_mm"]) * 1e-3, float(body.get("loss_tangent") or 0.0),
                    float(body.get("impedance") or 50.0))
            except (KeyError, TypeError, ValueError) as exc:
                raise _Refused(f"patch antenna: {exc}") from None
            self._put(project, made["description"])
            return {**self._state(project), "design": made["design"]}
        elif action == "example":
            from openem import antennas

            if body.get("name") not in EXAMPLES:
                raise _Refused(f"no such example; there are {sorted(EXAMPLES)}")
            self._put(project, getattr(antennas, EXAMPLES[body["name"]])())
        elif action == "import":
            self._import(project, *importing.received(body))
        elif action == "chat":
            self._chat(project, _message(body))
        elif action == "delete":
            self.store.delete(project)
            self._previews.pop(project, None)
            with self._turns_lock:
                for key in [k for k in self._turns if k[0] == project]:
                    del self._turns[key]
            return {"ok": True}
        elif action == "runs":
            return {"run": self._start(project), **self._state(project)}
        return self._state(project)

    def _run(self, method, body, project, run):
        status = self.store.read(project, "status.json", run=run, default={})
        out = {"run": run, "status": status,
               "chat": self._run_messages(project, run),
               **self._chatting((project, run))}
        if status.get("state") == "done":
            out["results"] = self._load_results(project, run)
        return out

    def _run_stop(self, method, body, project, run):
        if method != "POST":
            raise _Refused("stopping a run is a POST")
        self.store.folder(project, run)                   # StoreError when there is no such run
        stop = self._stop.get((project, run))
        if stop is None:
            raise _Refused("this run is not waiting or running")
        stop.set()
        return {"run": run, "stopping": True}

    def _run_chat(self, method, body, project, run):
        if method != "POST":
            raise _Refused("this address takes POST requests")
        text = _message(body)
        status = self.store.read(project, "status.json", run=run, default={})
        if status.get("state") != "done":
            raise _Refused("this run has no results yet")
        folder = self.store.folder(project, run)

        def work(turn):
            with self._chat_locks[project, run]:
                history = self.store.lines(project, "chat.jsonl", run=run)
                user = {"role": "user", "content": text}
                tools, handlers = assistant.result_tools(
                    folder, plot=lambda *chart: self._plot(project, run, *chart))
                system = assistant.results_system(
                    json.loads((folder / "description.json").read_text()),
                    studio.overview(folder), self._before(project, run), charts=True)
                added = assistant.turn(assistant.prepare(system, history + [user]), tools,
                                       turn.watched(handlers), self.model)
                self.store.append(project, "chat.jsonl", [user] + added, run=run)

        self._answer((project, run), text, work)
        return {"chat": self._run_messages(project, run), **self._chatting((project, run))}

    # -- the pieces ---------------------------------------------------------------------------

    def _preview(self, project: str, description) -> dict:
        key = json.dumps(description, sort_keys=True)
        cached = self._previews.get(project)
        if cached is None or cached[0] != key:
            cached = (key, studio.preview(description))
            self._previews[project] = cached
        return cached[1]

    def _put(self, project: str, description) -> dict:
        """Check a description, mesh it, and make it the current one of the project."""
        if not isinstance(description, dict):
            raise sp.SpecError("the description must be a JSON object")
        pv = self._preview(project, description)
        self.store.write(project, "description.json", description)
        changes = {"title": str(description["title"])[:120]} if description.get("title") else {}
        self.store.touch(project, **changes)
        if self.nodes is not None and self._place(pv["report"])[0] == "node":
            self.nodes.want()                  # a node that takes time to start can get ready
        return pv

    def _other_solver(self, project: str, description: dict, solver: str) -> list[str]:
        """Change the solver of a project. What only the other one has an entry for is left out, kept
        beside the description, and there again when the solver is changed back. Returns its names."""
        made, left = sp.for_solver(description, solver)
        kept = self.store.read(project, "left_out.json", default={})
        again = {path: {**kept[path], **(made.get(path) or {})} for path in kept}
        try:
            self._put(project, {**made, **again})
        except sp.SpecError:                     # the model has changed since
            self._put(project, made)
        self.store.write(project, "left_out.json", left)
        return [f"{path}.{key}" for path, keys in left.items() for key in keys]

    def _state(self, project: str) -> dict:
        description = self.store.read(project, "description.json")
        out = {"project": self.store.meta(project), "description": description, "preview": None,
               "error": None, "runs": self.store.runs(project),
               "chat": assistant.display(self.store.lines(project, "chat.jsonl")),
               **self._chatting((project,))}
        if description is not None:
            try:
                out["preview"] = self._preview(project, description)
            except sp.SpecError as exc:
                out["error"] = str(exc)
        return out

    def _chat(self, project: str, text: str) -> None:
        def work(turn):
            with self._chat_locks[project]:
                history = self.store.lines(project, "chat.jsonl")
                user = {"role": "user", "content": text}
                tools, handlers = assistant.setup_tools(
                    get=lambda: self.store.read(project, "description.json"),
                    put=lambda description: self._put(project, description),
                    results=lambda run=None: self._run_summary(project, run),
                    feature=lambda run, *args: studio.feature(
                        self.store.folder(project, self._finished(project, run)), *args))
                system = assistant.setup_system(self.store.read(project, "description.json"))
                added = assistant.turn(assistant.prepare(system, history + [user]), tools,
                                       turn.watched(handlers), self.model)
                self.store.append(project, "chat.jsonl", [user] + added)
                self.store.touch(project)

        self._answer((project,), text, work)

    def _finished(self, project: str, run: str | None = None) -> str:
        """The finished run that is meant: the one named, or the latest."""
        done = [r["run"] for r in self.store.runs(project) if r.get("state") == "done"]
        if not done:
            raise ValueError("no run of this project has finished yet")
        if run is not None and run not in done:
            raise ValueError(f"no finished run {run!r}; the finished runs are {done}")
        return done[0] if run is None else run

    def _plot(self, project: str, run: str, title, curves, f_min, f_max) -> dict:
        """Check the chart that the results chat of ``run`` wants to show.

        Returns what is stored with the conversation, ``{"plot": {"title", "f_min_hz",
        "f_max_hz", "curves": [{"quantity", "port", "other_port", "run"}]}}``: the chart
        without its numbers, which :meth:`_run_messages` reads when the page asks.
        """
        if not isinstance(curves, list) or not 1 <= len(curves) <= PLOT_CURVES:
            raise ValueError(f"a chart has one to {PLOT_CURVES} curves")
        chart = {"title": str(title or "")[:120], "f_min_hz": f_min, "f_max_hz": f_max,
                 "curves": []}
        for c in curves:
            if not isinstance(c, dict) or not {"quantity", "port"} <= set(c):
                raise ValueError("a curve is an object with a quantity and a port")
            one = {"quantity": c["quantity"], "port": c["port"],
                   "other_port": c.get("other_port"),
                   "run": self._finished(project, c.get("run") or run)}
            self._series(project, one, f_min, f_max)     # raises what is wrong with the curve
            chart["curves"].append(one)
        return {"plot": chart}

    def _series(self, project: str, curve: dict, f_min, f_max) -> dict:
        return studio.series(self.store.folder(project, curve["run"]), curve["quantity"],
                             curve["port"], curve["other_port"], f_min, f_max)

    def _run_messages(self, project: str, run: str) -> list:
        """The results chat of a run as the page shows it, with the numbers of its charts."""
        shown = assistant.display(self.store.lines(project, "chat.jsonl", run=run))
        for m in shown:
            chart = m.get("plot")
            if chart is None:
                continue
            try:
                m["plot"] = {**chart, "curves": [
                    {**c, **self._series(project, c, chart["f_min_hz"], chart["f_max_hz"])}
                    for c in chart["curves"]]}
            except (KeyError, TypeError, ValueError, OSError):
                del m["plot"]                 # a run it shows is gone: the line stays, no chart
        return shown

    def _before(self, project: str, run: str) -> dict | None:
        """The finished run before ``run``, which the results chat compares with."""
        done = [r["run"] for r in self.store.runs(project) if r.get("state") == "done"]
        earlier = done[done.index(run) + 1:]              # the newest comes first
        if not earlier:
            return None
        return {"run": earlier[0],
                "simulation": self.store.read(project, "description.json", run=earlier[0]),
                "summary": studio.overview(self.store.folder(project, earlier[0]))}

    def _run_summary(self, project: str, run: str | None = None) -> dict:
        """What the setup chat reads of a finished run: the latest one, or the one named."""
        done = [r["run"] for r in self.store.runs(project) if r.get("state") == "done"]
        if not done:
            return {"finished_runs": [], "note": "no run of this project has finished yet"}
        run = self._finished(project, run)
        folder = self.store.folder(project, run)
        description = self.store.read(project, "description.json", run=run)
        status = self.store.read(project, "status.json", run=run, default={})
        return {"finished_runs": done, "run": run, "description": description,
                "cells": status.get("cells"), "time_steps": status.get("time_steps"),
                "results": studio.overview(folder)}

    def _import(self, project: str, files: dict, options: dict) -> None:
        """Make the project of another program the current description. What became of its features is
        said in the chat, where the language model reads it too."""
        text = "Import " + ", ".join(sorted(files))

        def work(turn):
            with self._importing:
                out = importing.convert(files, {**options, "work": FINER_SECONDS * self._speed()})
            description, said = out["description"], []
            if description is None:
                said.append(f"The project was not imported: {out['error']}")
            else:
                said.append("The project is now the model of this page. Look at the mesh and at the list below "
                            "before you run it.")
                with self._chat_locks[project]:
                    self.store.write(project, "description.json", description)
                    self.store.touch(project, **({"title": str(description["title"])[:120]}
                                                 if description.get("title") else {}))
                try:
                    self._preview(project, description)
                except sp.SpecError as exc:
                    said[0] = f"The project was read, but its model cannot be meshed yet: {exc}"
            if out["report"]:
                said.append(out["report"])
            with self._chat_locks[project]:
                self.store.append(project, "chat.jsonl", [{"role": "user", "content": text},
                                                          {"role": "assistant", "content": "\n\n".join(said)}])

        self._answer((project,), text, work)

    def _answer(self, key: tuple, text: str, work) -> None:
        """Answer a chat message in the background and wait a while for it.

        ``work(turn)`` asks the model and stores the conversation. What it raises within the
        wait is raised here; what it raises later stays on the turn for :meth:`_chatting`.
        """
        with self._turns_lock:
            current = self._turns.get(key)
            if current is not None and not current.done.is_set():
                raise _Refused("the previous message is still being answered")
            turn = self._turns[key] = _Turn(text)

        def run():
            try:
                work(turn)
            except Exception as exc:  # reported to the user; the conversation stays as it was
                turn.error = exc
                # the log of the server keeps the reason: the page only shows it until the next
                # message, and the conversation does not hold the message at all
                print(f"chat of {'/'.join(key)}: a message of {len(text)} characters was not "
                      f"answered after {time.time() - turn.started:.1f} s: "
                      f"{_why(exc)['error'][:600]}", file=sys.stderr, flush=True)
            finally:
                turn.done.set()
            if turn.error is None:
                self._forget(key, turn)

        threading.Thread(target=run, daemon=True).start()
        if turn.done.wait(self.chat_wait):
            self._forget(key, turn)
            if turn.error is not None:
                raise turn.error

    def _forget(self, key: tuple, turn: _Turn) -> None:
        with self._turns_lock:
            if self._turns.get(key) is turn:
                del self._turns[key]

    def _chatting(self, key: tuple) -> dict:
        """``pending`` and ``chat_error`` of the chat of a project or of a run."""
        turn = self._turns.get(key)
        return dict(_QUIET) if turn is None else turn.shown()

    def _speed(self, work: float | None = None, seconds: float | None = None) -> float:
        """Cells times time steps this machine solves in a second, as its last runs went (kept
        in ``speed.json`` next to the projects); with arguments, a finished run is added."""
        from openem import knobs

        path = self.store.root / "speed.json"
        try:
            speed = float(json.loads(path.read_text())["cell_steps_per_second"])
        except (OSError, ValueError, KeyError, TypeError):
            speed = None
        if work and seconds and seconds > 1.0:
            speed = work / seconds if speed is None else 0.5 * (speed + work / seconds)
            try:
                path.write_text(json.dumps({"cell_steps_per_second": speed}))
            except OSError:
                pass
        return speed or compute.RATE[knobs.env("ENGINE")]

    @staticmethod
    def _amount(report: dict) -> float:
        """The work of a run with FDTD: cells times the most time steps it may take, for every port that
        is driven; 0 for finite elements."""
        if "solver" in report:
            return 0.0
        return float(report["total_cells_with_absorber"]) * report["time_steps"] * report["runs"]

    def _place(self, report: dict) -> tuple[str | None, str]:
        """Where a run of a mesh goes: ``("here", "")``, ``("node", "")``, or ``(None, why)``
        when neither this machine nor a compute node takes it. Finite elements count as so many
        cells of FDTD as take the same memory."""
        from openem import knobs

        node = None if self.nodes is None else self.nodes.outlook()
        if "solver" not in report:
            cells = cells_there = report["total_cells_with_absorber"]
            coarser = "use a coarser mesh or a smaller domain"

            def said(cells):
                return f"{cells:,} cells"

            def seconds():
                work = self._amount(report)
                return work / self._speed(), work / node["rate"]
        elif report["expected"] is None:               # nothing is known without Gmsh
            if node is not None:
                return "node", ""
            return ("here", "") if self.max_cells is None else (
                None, "this server cannot tell how large the run with finite elements gets, since Gmsh is "
                      "not installed here or needs too long for this model, and no compute node is connected "
                      "at the moment: try again later, or leave \"solver\" out, which takes FDTD")
        else:
            here, there = (report["expected"]["cpu" if engine == "cpu" else "gpu"]
                           for engine in (knobs.env("ENGINE"), "gpu"))
            cells, cells_there = (on["memory_bytes"] / CELL_BYTES for on in (here, there))
            coarser = "lower mesh.density or the highest frequency, or take a smaller domain"

            def said(cells):
                return f"{cells * CELL_BYTES / 1e9:.3g} GB of memory"

            def seconds():
                return here["seconds"], there["seconds"]
        fits_here = self.max_cells is None or cells <= self.max_cells
        too_large = f"{said(cells)} is above the limit of this server ({said(self.max_cells or 0)})"
        if self.nodes is None:
            return ("here", "") if fits_here else (None, f"{too_large}: {coarser}")
        if node is None:
            return ("here", "") if fits_here else (
                None, f"{too_large} and no compute node is connected at the moment: {coarser}, "
                      "or try again later")
        on_here, on_node = seconds()
        fits = cells_there <= self.nodes.max_cells and on_node <= self.nodes.max_seconds
        if not fits_here:
            if fits:
                return "node", ""
            if cells_there > self.nodes.max_cells:
                return None, (f"{said(cells_there)} is above the limit of the compute nodes "
                              f"({said(self.nodes.max_cells)}): {coarser}")
            much = "about" if "solver" in report else "up to"      # with FDTD the field may be gone sooner
            return None, (f"this run would take {much} {on_node / 60:.0f} minutes on a compute "
                          f"node and {self.nodes.max_seconds / 60:g} minutes is the longest a "
                          "run may take there: use a coarser mesh or a shorter run time")
        if not fits:
            return "here", ""
        if self.max_seconds is not None and on_here > self.max_seconds:
            return "node", ""
        return ("node" if node["wait"] + compute.OVERHEAD + on_node < on_here else "here"), ""

    def _start(self, project: str) -> str:
        description = self.store.read(project, "description.json")
        if description is None:
            raise _Refused("there is no simulation to run yet")
        report = self._preview(project, description)["report"]     # refuses what cannot be built
        where, why = self._place(report)
        if where is None:
            raise _Refused(why)
        free = shutil.disk_usage(self.store.root).free
        if free < MIN_FREE_BYTES:
            raise _Refused(f"the disk that holds the projects has {free / 1e9:.1f} GB left and a run "
                           f"is not started below {MIN_FREE_BYTES / 1e9:.0f} GB: free some space "
                           "first (deleted projects are kept in the .trash folder next to the "
                           "projects)")
        run = self.store.new_run(project)
        self.store.write(project, "description.json", description, run=run)
        self._stop[(project, run)] = threading.Event()
        if where == "node":
            threading.Thread(target=self._work, args=(project, run, 0.0, True),
                             daemon=True).start()
        else:                    # with compute nodes, the speed of this machine is learnt
            self._queue.put((project, run, self._amount(report) if self.nodes else 0.0))
        return run

    def _load_results(self, project: str, run: str) -> dict:
        key = (project, run)
        if key not in self._results:
            self._results[key] = studio.results(self.store.folder(project, run))
            while len(self._results) > 4:
                self._results.popitem(last=False)
        self._results.move_to_end(key)
        return self._results[key]

    def _loop(self) -> None:
        while True:
            self._work(*self._queue.get())

    def _work(self, project: str, run: str, work: float, on_node: bool = False) -> None:
        """See a run through, here (one after the other, holding the lock of the GPU) or on a
        compute node, and leave its outcome in ``status.json``. ``work`` is the amount of work
        of a run solved here whose speed is to be remembered, else 0."""
        stop = self._stop.setdefault((project, run), threading.Event())
        limit = None if on_node else self.max_seconds        # a node keeps its own time
        status = {"state": "running", "started": round(time.time(), 3), "phase": "starting",
                  "where": "node" if on_node else "here"}
        try:
            if stop.is_set():
                raise studio.RunStopped("stopped before it started")
            folder = self.store.folder(project, run)
            description = self.store.read(project, "description.json", run=run)
            self.store.write(project, "status.json", status, run=run)
            clock = {}

            def progress(phase, step=None, steps=None):
                if stop.is_set():
                    raise studio.RunStopped("stopped on request")
                if limit is not None and time.time() - clock["began"] > limit:
                    raise studio.RunStopped(
                        f"stopped after {limit / 60:g} minutes, the longest a run may take on "
                        "this server: a coarser mesh or a shorter run time makes it fit")
                status["phase"] = phase
                status.pop("step", None)
                status.pop("steps", None)
                if step is not None:
                    status.update(step=int(step), steps=int(steps))
                self.store.write(project, "status.json", status, run=run)

            if on_node:
                clock["began"] = time.time()
                info = self.nodes.run(description, folder, progress)
            else:
                with self.gpu:
                    clock["began"] = time.time()
                    status["started"] = round(clock["began"], 3)      # not the wait for the lock
                    info = self.runner(description, folder, progress)
                if work:
                    self._speed(work, info.get("seconds"))
            status.update(info, state="done")
        except studio.RunStopped as exc:
            status.update(state="error", error=f"the run was {exc}", stopped=True)
        except compute.NodeError as exc:
            status.update(state="error", error=str(exc))
        except ModuleNotFoundError as exc:
            missing = exc.name or "a package"
            hint = (" A simulation needs an NVIDIA GPU and CuPy (pip install cupy-cuda12x), "
                    "or OPENEM_ENGINE=cpu to run on the slower numpy solver"
                    if missing.startswith("cupy") else "")
            status.update(state="error", error=f"{missing} is not installed on this "
                                               f"machine.{hint}")
        except Exception as exc:  # every failure goes to the page instead of ending the worker
            status.update(state="error", error=f"{type(exc).__name__}: {exc}",
                          trace=traceback.format_exc(limit=6))
        for key in ("phase", "step", "steps"):
            status.pop(key, None)
        status["finished"] = round(time.time(), 3)
        self._stop.pop((project, run), None)
        try:
            self.store.write(project, "status.json", status, run=run)
            self.store.touch(project)
        except StoreError:
            pass                                   # the project was deleted meanwhile

    def _recover(self) -> None:
        """Runs that a previous server left unfinished did not survive it: say so."""
        for meta in self.store.projects():
            for status in self.store.runs(meta["id"]):
                if status.get("state") in ("queued", "running"):
                    run = status.pop("run")
                    status.update(state="error", finished=round(time.time(), 3),
                                  error="the server was stopped before this run finished")
                    status.pop("phase", None)
                    self.store.write(meta["id"], "status.json", status, run=run)
