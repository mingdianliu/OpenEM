# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Compute nodes: other machines that solve runs for a server.

A server started with ``openem serve --node-token-file FILE`` keeps a queue of runs for compute
nodes. A node is a program on a machine with a GPU: it asks the server for work, solves what it
is handed and sends the result files back. ``openem node`` is such a program; anything else
that speaks the four requests below can take its place, for instance a program that passes the
work on to the batch system of a cluster. The node always calls the server, never the other
way round, so it needs no open port and may sit behind a firewall.

    POST /api/nodes/next                  {"node", "ready", "start_seconds", "rate"}
                                          -> {"task": null | {"id", "description"}, "wanted"}
    POST /api/nodes/tasks/<id>/progress   {"phase", "step", "steps"} -> {"stop": bool}
    POST /api/nodes/tasks/<id>/files/<name>?offset=N    bytes of a result file, in pieces
    POST /api/nodes/tasks/<id>/done       {"info": {...}} or {"error": "..."} -> {}

Every request carries ``Authorization: Bearer <token>``, the content of the token file.

``next`` is asked every few seconds by a node that has nothing in hand. ``ready`` says whether
the node could start a run at once; one that first has to start a machine or wait for a batch
job says ``false`` and how long that takes (``start_seconds``). ``rate`` is its speed in cells
times time steps per second (:data:`RATE` when it does not say). From these the server decides
whether a run is finished sooner here or on the node (:meth:`Nodes.outlook`). ``wanted`` in the
answer says that somebody is preparing a run a node would take, which is the moment for a node
that takes time to start to get ready.

While it works on a task a node reports its ``progress`` at least every :data:`LEASE` seconds;
the answer tells it when the visitor has stopped the run. The result files are those of
:func:`openem.ui.studio.run`.
"""
from __future__ import annotations

import hmac
import json
import pathlib
import re
import shutil
import threading
import time
import uuid

from openem.ui import studio

SEEN = 30.0                # seconds after its last request a node still counts as connected
LEASE = 120.0              # seconds without a word from the node before its task is given up
WAIT = 1200.0              # seconds a run waits for a node to take it and to start
WANTED = 600.0             # seconds a visitor's preparation keeps ``wanted`` up
OVERHEAD = 20.0            # seconds a run on a node takes on top of the solving
PIECE = 8 << 20            # bytes of a result file in one request
MAX_FILE = 256 << 20       # bytes of one result file
#: Cells times time steps per second of the two solvers, counted with the most time steps a run
#: may take (it usually ends earlier): what is assumed of a machine until it has been measured.
RATE = {"gpu": 2.0e9, "cpu": 1.0e8}
FILES = re.compile(r"^(description\.json|setup\.json|monitors\.json|ports\.npz|monitors\.npz|"
                   r"result\.s\d{1,3}p)$")
_ID = re.compile(r"^[a-f0-9]{12}$")


class NodeError(RuntimeError):
    """A run on a compute node did not come back; the message is for the visitor."""


class _Task:
    def __init__(self, description: dict, folder: pathlib.Path) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.description, self.folder = description, folder
        self.created = self.touched = time.time()
        self.state = "waiting"                  # waiting, taken, done, failed
        self.node, self.phase, self.step, self.steps = "", "", None, None
        self.stop = False
        self.info: dict | None = None
        self.error = ""

    @property
    def incoming(self) -> pathlib.Path:
        return self.folder / ".incoming"


class Nodes:
    """The runs handed to compute nodes, and the nodes that have asked for work.

    Args:
        token: What a node has to send; at least 20 characters.
        max_cells: Largest grid a node is given, absorber included.
        max_seconds: Longest the solving may take on a node, judged beforehand from the node's
            speed: a GPU run cannot be stopped half way.
    """

    def __init__(self, token: str, max_cells: int = 200_000_000,
                 max_seconds: float = 1800.0) -> None:
        token = (token or "").strip()
        if len(token) < 20:
            raise ValueError("the token of the compute nodes has to be at least 20 characters")
        self._token = token.encode()
        self.max_cells, self.max_seconds = int(max_cells), float(max_seconds)
        self._lock = threading.Condition()
        self._tasks: dict[str, _Task] = {}
        self._waiting: list[_Task] = []
        self._seen: dict[str, dict] = {}
        self._wanted_until = 0.0

    # -- what the server asks -----------------------------------------------------------------

    def authorized(self, headers) -> bool:
        sent = (headers.get("Authorization") or "").encode()
        return hmac.compare_digest(sent, b"Bearer " + self._token)

    def outlook(self) -> dict | None:
        """``{"name", "wait", "rate"}`` of the node a run would be finished on soonest, or None
        when no node is connected. ``wait`` is the time in seconds before it starts solving."""
        now, best = time.time(), None
        with self._lock:
            ahead = len(self._waiting) + sum(1 for t in self._tasks.values() if t.state == "taken")
            for name, node in self._seen.items():
                if now - node["at"] > SEEN:
                    continue
                wait = (0.0 if node["ready"] else node["start_seconds"]) + 60.0 * ahead
                if best is None or wait < best["wait"]:
                    best = {"name": name, "wait": wait, "rate": node["rate"]}
        return best

    def want(self) -> None:
        """A visitor is preparing a run that would go to a node."""
        with self._lock:
            self._wanted_until = time.time() + WANTED

    def run(self, description: dict, folder, progress=lambda phase, step=None, steps=None: None
            ) -> dict:
        """Have a node solve a description and put its result files into ``folder``; a stand-in
        for :func:`openem.ui.studio.run`, with the same arguments and answer.

        Raises:
            NodeError: no node took the run, or the node failed or fell silent.
            openem.ui.studio.RunStopped: ``progress`` raised it; the node is told to stop.
        """
        task = _Task(description, pathlib.Path(folder))
        with self._lock:
            self._tasks[task.id] = task
            self._waiting.append(task)
        try:
            progress("waiting for a compute node")
            while True:
                with self._lock:
                    self._lock.wait(1.0)
                    state, node, phase = task.state, task.node, task.phase
                    step, steps, touched = task.step, task.steps, task.touched
                if state == "done":
                    return dict(task.info)
                if state == "failed":
                    raise NodeError(task.error)
                now = time.time()
                if state == "waiting":
                    if now - task.created > WAIT:
                        raise NodeError(f"no compute node took the run within {WAIT / 60:g} "
                                        "minutes")
                    progress("waiting for a compute node")
                    continue
                if now - touched > LEASE:
                    raise NodeError(f"the compute node ({node}) stopped answering")
                if now - task.created > WAIT + self.max_seconds:
                    raise NodeError(f"the compute node ({node}) did not finish within "
                                    f"{(WAIT + self.max_seconds) / 60:g} minutes")
                words = f"on the compute node {node}: {phase or 'starting'}"
                if step is None:
                    progress(words)
                else:
                    progress(words, step, steps)
        except BaseException:
            with self._lock:
                task.stop = True
                if task in self._waiting:
                    self._waiting.remove(task)
            raise
        finally:
            shutil.rmtree(task.incoming, ignore_errors=True)
            threading.Timer(LEASE, self._forget, (task.id,)).start()

    def _forget(self, task_id: str) -> None:
        with self._lock:
            self._tasks.pop(task_id, None)

    # -- what a node asks ---------------------------------------------------------------------

    def next_task(self, body: dict) -> dict:
        name = str(body.get("node") or "node")[:40]
        try:
            start = max(0.0, float(body.get("start_seconds") or 0.0))
            rate = float(body.get("rate") or RATE["gpu"])
        except (TypeError, ValueError):
            raise ValueError("start_seconds and rate are numbers") from None
        if not rate > 0:
            raise ValueError("rate is a positive number")
        now = time.time()
        with self._lock:
            self._seen[name] = {"at": now, "ready": bool(body.get("ready", True)),
                                "start_seconds": start, "rate": rate}
            for gone in [n for n, node in self._seen.items() if now - node["at"] > 3600.0]:
                del self._seen[gone]
            if not self._waiting:
                return {"task": None, "wanted": now < self._wanted_until}
            task = self._waiting.pop(0)
            task.state, task.node, task.touched = "taken", name, now
            self._lock.notify_all()
            return {"task": {"id": task.id, "description": task.description}, "wanted": True}

    def _taken(self, task_id: str) -> _Task | None:
        """The task a node is working on, with the node marked as heard from just now."""
        task = self._tasks.get(task_id) if _ID.match(task_id or "") else None
        if task is None or task.state != "taken" or task.stop:
            return None
        task.touched = time.time()
        if task.node in self._seen:
            self._seen[task.node]["at"] = task.touched
        return task

    def progress(self, task_id: str, body: dict) -> dict:
        with self._lock:
            task = self._taken(task_id)
            if task is None:
                return {"stop": True}
            task.phase = str(body.get("phase") or "")[:80]
            try:
                task.step, task.steps = int(body["step"]), int(body["steps"])
            except (KeyError, TypeError, ValueError):
                task.step = task.steps = None
            self._lock.notify_all()
            return {"stop": False}

    def file(self, task_id: str, name: str, offset: int, data: bytes) -> tuple[int, dict]:
        """Add a piece to a result file of a task; ``(status code, answer)``."""
        if not FILES.match(name or ""):
            return 400, {"error": f"not a result file of a run: {name!r}"}
        with self._lock:
            task = self._taken(task_id)
            if task is None:
                return 404, {"error": "no such task", "stop": True}
            task.incoming.mkdir(parents=True, exist_ok=True)
            path = task.incoming / name
            size = path.stat().st_size if path.exists() else 0
            if offset != size:
                return 409, {"error": "the piece does not follow what is here", "size": size}
            if size + len(data) > MAX_FILE:
                return 413, {"error": f"{name} is larger than {MAX_FILE >> 20} MiB"}
            with open(path, "ab") as fh:
                fh.write(data)
            return 200, {"size": size + len(data)}

    def done(self, task_id: str, body: dict) -> tuple[int, dict]:
        with self._lock:
            task = self._taken(task_id)
            if task is None:
                return 404, {"error": "no such task", "stop": True}
            if body.get("error"):
                task.state, task.error = "failed", str(body["error"])[:2000]
            else:
                try:
                    info = {k: body["info"][k] for k in ("cells", "time_steps", "seconds")}
                    info = {"cells": int(info["cells"]), "time_steps": int(info["time_steps"]),
                            "seconds": round(float(info["seconds"]), 2)}
                    json.loads((task.incoming / "description.json").read_text())
                except (KeyError, TypeError, ValueError, OSError):
                    return 400, {"error": "done needs info with cells, time_steps and seconds, "
                                          "after description.json has been sent"}
                for path in task.incoming.iterdir():
                    path.replace(task.folder / path.name)
                task.state, task.info = "done", info
            self._lock.notify_all()
            return 200, {}

    def handle(self, path: str, headers, read) -> tuple[int, dict]:
        """Answer a request of a node. ``read(limit)`` returns the body, or None when it is
        longer than ``limit`` bytes."""
        if not self.authorized(headers):
            return 401, {"error": "the token of a compute node is needed"}
        path, _, query = path.partition("?")
        parts = path.split("/")[3:]                              # after /api/nodes/
        kind = (headers.get("Content-Type") or "").split(";")[0].strip()
        if len(parts) == 4 and parts[0] == "tasks" and parts[2] == "files":
            data = read(PIECE)
            if data is None:
                return 413, {"error": f"a piece is at most {PIECE >> 20} MiB"}
            m = re.fullmatch(r"offset=(\d{1,12})", query)
            if kind != "application/octet-stream" or not m:
                return 400, {"error": "a piece is sent as application/octet-stream to "
                                      ".../files/<name>?offset=N"}
            return self.file(parts[1], parts[3], int(m.group(1)), data)
        data = read(1 << 20)
        try:
            body = json.loads(data or b"{}") if data is not None else None
        except ValueError:
            body = None
        if kind != "application/json" or not isinstance(body, dict):
            return 400, {"error": "the request is a JSON object of at most 1 MiB"}
        try:
            if parts == ["next"]:
                return 200, self.next_task(body)
            if len(parts) == 3 and parts[0] == "tasks" and parts[2] == "progress":
                return 200, self.progress(parts[1], body)
            if len(parts) == 3 and parts[0] == "tasks" and parts[2] == "done":
                return self.done(parts[1], body)
        except ValueError as exc:
            return 400, {"error": str(exc)}
        return 404, {"error": "not found"}


# ---------------------------------------------------------------------------------------------
# The node's side
# ---------------------------------------------------------------------------------------------

class Link:
    """The requests of a node to its server.

    Args:
        server: Address of the server, with the path it is served under when it sits behind a
            reverse proxy (``https://example.org/openem``).
        token: The content of the server's token file.
    """

    def __init__(self, server: str, token: str, timeout: float = 60.0) -> None:
        self.base = server.rstrip("/") + "/api/nodes/"
        self.token, self.timeout = token.strip(), timeout

    def post(self, path: str, body) -> dict:
        import urllib.error
        import urllib.request

        raw = isinstance(body, (bytes, bytearray))
        req = urllib.request.Request(
            self.base + path, data=bytes(body) if raw else json.dumps(body).encode(),
            headers={"Authorization": "Bearer " + self.token,
                     "Content-Type": "application/octet-stream" if raw else "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read(1 << 24) or b"{}")
        except urllib.error.HTTPError as exc:
            try:
                answer = json.loads(exc.read(1 << 16))
            except ValueError:
                answer = {}
            raise NodeError(f"the server answered {exc.code}: "
                            f"{answer.get('error') or exc.reason}") from None

    def send_files(self, task_id: str, folder) -> list[str]:
        """Send the result files found in ``folder``; the names sent."""
        sent = []
        for path in sorted(pathlib.Path(folder).iterdir()):
            if not path.is_file() or not FILES.match(path.name):
                continue
            offset = 0
            with open(path, "rb") as fh:
                while True:
                    piece = fh.read(PIECE)
                    if not piece and offset:
                        break
                    self.post(f"tasks/{task_id}/files/{path.name}?offset={offset}", piece)
                    offset += len(piece)
                    if not piece:
                        break
            sent.append(path.name)
        return sent


def serve(server: str, token: str, name: str = "node", work=None, runner=None,
          rate: float | None = None, poll: float = 2.0, stop: threading.Event | None = None,
          log=print) -> None:
    """Be a compute node: ask ``server`` for runs, solve them on this machine and send the
    results back, until interrupted.

    Args:
        work: Folder for the files of the run in hand (a temporary one by default).
        runner: ``runner(description, folder, progress) -> {...}``; by default
            :func:`openem.ui.studio.run`.
        rate: Speed of this machine in cells times time steps per second; by default
            :data:`RATE` of the solver in use.
        stop: Set it to end the node after the run in hand; None to go on for good.
    """
    import tempfile

    from openem import knobs

    link, runner = Link(server, token), runner or studio.run
    hello = {"node": name, "ready": True, "rate": rate or RATE[knobs.env("ENGINE")]}
    while stop is None or not stop.is_set():
        try:
            task = link.post("next", hello).get("task")
        except (NodeError, OSError) as exc:
            log(f"the server cannot be asked: {exc}")
            time.sleep(5 * poll)
            continue
        if not task:
            time.sleep(poll)
            continue
        log(f"run {task['id']}: started")
        with tempfile.TemporaryDirectory(dir=work) as folder:
            try:
                info = _solve(link, task, pathlib.Path(folder), runner)
                link.send_files(task["id"], folder)
                link.post(f"tasks/{task['id']}/done", {"info": info})
                log(f"run {task['id']}: done, {info['cells']:,} cells in {info['seconds']} s")
            except studio.RunStopped:
                log(f"run {task['id']}: stopped by the server")
            except Exception as exc:  # the failure of a run is its answer
                log(f"run {task['id']}: failed, {type(exc).__name__}: {exc}")
                try:
                    link.post(f"tasks/{task['id']}/done",
                              {"error": f"{type(exc).__name__}: {exc}"})
                except (NodeError, OSError):
                    pass


def _solve(link: Link, task: dict, folder: pathlib.Path, runner) -> dict:
    """Run a task while a thread keeps the server posted about it."""
    state = {"phase": "starting", "step": None, "steps": None, "stop": False, "over": False}

    def tell():
        while not state["over"]:
            body = {"phase": state["phase"]}
            if state["step"] is not None:
                body.update(step=state["step"], steps=state["steps"])
            try:
                state["stop"] = state["stop"] or bool(
                    link.post(f"tasks/{task['id']}/progress", body).get("stop"))
            except (NodeError, OSError):
                pass
            time.sleep(2.0)

    def progress(phase, step=None, steps=None):
        if state["stop"]:
            raise studio.RunStopped("stopped on request")
        state.update(phase=phase, step=step, steps=steps)

    teller = threading.Thread(target=tell, daemon=True)
    teller.start()
    try:
        return runner(task["description"], folder, progress)
    finally:
        state["over"] = True
        teller.join(10.0)
