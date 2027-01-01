# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""``openem serve``: the website's pages plus a small JSON API that runs simulations on this
machine.

    GET  /api/health            {"ok": true, "version": ..., "studio": true, "engine": ...}
    GET  /api/templates         the template table
    POST /api/run               {"template": "slab", "params": {...}} -> {"job": id}
    GET  /api/result/<id>       {"state": "queued" | "running" | "done" | "error", ...}
    /api/studio, /api/projects  the chat page: see :mod:`openem.ui.api`

It listens on 127.0.0.1 only. Requests are refused unless the Host header names this server
(against DNS rebinding), and a POST must come from the same origin and carry JSON, so a page on
another site cannot drive the local machine from your browser. Simulations run one at a time.

**Behind a reverse proxy.** To let a group use one machine, a web server on the same machine
forwards a path of its site to this server (which still listens on 127.0.0.1 only), and
``openem serve --public-origin https://example.org --auth-url http://127.0.0.1:PORT/...`` names
the origin the pages are then served from and where to ask whether a visitor is signed in. See
:class:`Access` for the rules; ``docs/chat.md`` has a worked example.

**Compute nodes.** With ``--node-token-file`` the requests under ``/api/nodes/`` are answered
as well: they come from other machines that solve runs for this server and are let in by the
secret in that file instead of a sign-in (:mod:`openem.ui.nodes`).
"""
from __future__ import annotations

import hashlib
import http.server
import json
import pathlib
import queue
import re
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from functools import partial

import numpy as np

from openem.ui import importing
from openem.ui import nodes as compute
from openem.ui import studio as chat_runs
from openem.ui import templates as tpl
from openem.ui.api import Studio
from openem.ui.store import StoreError

MAX_CELLS = 50_000_000
FIELD_MAX = 240          # longest side of the field image sent back
MAX_BODY = 4 << 20       # bytes of a request to the chat page (a description with its polygons)

#: Held by whatever is running a simulation, so that only one holds the GPU at a time.
GPU = threading.Lock()


def allowed(headers, port: int, post: bool) -> bool:
    """Same-host check for every request; same-origin JSON check for a POST."""
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if headers.get("Host") not in hosts:
        return False
    if not post:
        return True
    origin = headers.get("Origin")
    if origin is not None and origin not in {f"http://{h}" for h in hosts}:
        return False
    return (headers.get("Content-Type") or "").split(";")[0].strip() == "application/json"


#: Headers a reverse proxy adds; a request that carries one did not start on this machine.
FORWARDED = ("X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto", "Forwarded")
LOOPBACK = ("127.0.0.1", "localhost", "::1")


class Access:
    """Who may use the server.

    A request made on this machine (its Host header names ``127.0.0.1:port`` or
    ``localhost:port`` and no proxy has touched it) is checked as before, by :func:`allowed`.

    Every other request has to come through a reverse proxy on one of the ``public_origins``:

    - its Host header is the host of a public origin;
    - a POST carries that origin in its Origin header (a browser always sends it with a POST),
      and JSON;
    - the visitor is signed in. The server passes the request's cookies to ``auth_url`` and
      expects a JSON object back whose ``"user"`` is not null; that is the answer the site the
      proxy belongs to gives about its own sign-in cookie. Answers are remembered for
      ``cache_seconds``; anything else, a failure to ask included, counts as not signed in.

    ``auth_url`` has to be on this machine, since it is handed the visitors' cookies, and a
    public origin without it is refused: the server would be open to everybody.

    With ``invite_path`` a link to a page of this server can carry an invitation of the site:
    ``https://example.org/openem/chat.html#token=...``. The page that asks for the sign-in
    (:func:`sign_in_page`) then sends ``{"token": ...}`` as JSON to that path of the site and
    loads the page again once the site has answered with success, which is how the site
    signs a visitor in with its own cookie. The token stays in the browser until then: the
    part of an address behind ``#`` is not sent to a server.
    """

    def __init__(self, port: int, public_origins=(), auth_url: str | None = None,
                 cache_seconds: float = 30.0, invite_path: str | None = None) -> None:
        self.port = port
        self.origins = set()
        for origin in public_origins or ():
            u = urllib.parse.urlsplit(origin)
            if u.scheme not in ("http", "https") or not u.netloc or u.path not in ("", "/") \
                    or u.query or u.fragment:
                raise ValueError(f"a public origin looks like https://example.org, got {origin!r}")
            self.origins.add(f"{u.scheme}://{u.netloc}")
        self.hosts = {urllib.parse.urlsplit(o).netloc for o in self.origins}
        self.auth_url = auth_url
        if self.origins and not auth_url:
            raise ValueError("a public origin needs --auth-url: without a sign-in check the "
                             "server would be open to everybody who can reach the proxy")
        if auth_url:
            u = urllib.parse.urlsplit(auth_url)
            if u.scheme != "http" or u.hostname not in LOOPBACK:
                raise ValueError("--auth-url has to be an http address on this machine "
                                 f"(127.0.0.1 or localhost), got {auth_url!r}")
        if invite_path is not None:
            if not auth_url:
                raise ValueError("--invite-path needs --auth-url: there is no sign-in to invite to")
            if not re.fullmatch(r"/[A-Za-z0-9._~-][A-Za-z0-9._~/-]*", invite_path):
                raise ValueError("--invite-path is a path of the site such as /api/join, got "
                                 f"{invite_path!r}")
        self.invite_path = invite_path
        self.cache_seconds = cache_seconds
        self._cache: dict = {}
        self._lock = threading.Lock()

    def check(self, headers, post: bool) -> tuple[int, str] | None:
        """None when the request may go on, else ``(status code, reason)``."""
        local = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        host = headers.get("Host")
        if host in local and not any(headers.get(h) for h in FORWARDED):
            if allowed(headers, self.port, post):
                return None
            return 403, ("forbidden: same-origin JSON requests only" if post else "forbidden host")
        if host not in self.hosts:
            return 403, "forbidden host"
        if post:
            if headers.get("Origin") not in self.origins:
                return 403, "forbidden: the request has to come from a page of this site"
            if (headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                return 403, "forbidden: JSON requests only"
        if self.user(headers) is None:
            return 401, "sign in first"
        return None

    def user(self, headers) -> dict | None:
        """``{"name": ...}`` of the signed-in visitor of a request that came through the proxy,
        or None."""
        cookie = headers.get("Cookie") or ""
        if not cookie:
            return None
        key = hashlib.sha256(cookie.encode()).hexdigest()
        now = time.time()
        with self._lock:
            hit = self._cache.get(key)
            if hit and hit[0] > now:
                return hit[1]
        who = None
        try:
            req = urllib.request.Request(self.auth_url, headers={"Cookie": cookie,
                                                                 "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                answer = json.loads(resp.read(1 << 20))
            user = answer.get("user") if isinstance(answer, dict) else None
            if isinstance(user, dict):
                who = {"name": str(user.get("name") or "member")[:80]}
            elif user:
                who = {"name": str(user)[:80]}
        except (OSError, ValueError):
            who = None
        with self._lock:
            if len(self._cache) > 1000:
                self._cache.clear()
            # a refusal is remembered only briefly, so that signing in takes effect at once
            self._cache[key] = (now + (self.cache_seconds if who else 3.0), who)
        return who


SIGN_IN_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>OpenEM</title>
<style>body{font:16px/1.6 system-ui,sans-serif;max-width:34em;margin:18vh auto;padding:0 1.2em;
color:#1c1c1c}a{color:#0b57d0}</style></head><body>
<h1>OpenEM</h1>
<p id="note">This page is for signed-in members. <a href="/">Sign in to the site</a> first, then
<a href="">open this page again</a>.</p>
</body></html>
"""

# For a link with an invitation (#token=...): take the token out of the address, hand it to the
# site, and load the page again once the site has signed the visitor in.
INVITED = """<script>
(async () => {
  const token = new URLSearchParams(location.hash.slice(1)).get("token");
  if (!token) return;
  history.replaceState(null, "", location.pathname + location.search);
  const note = document.getElementById("note");
  note.textContent = "Signing you in ...";
  let ok = false;
  try {
    ok = (await fetch(JOIN, {method: "POST", headers: {"Content-Type": "application/json"},
                             body: JSON.stringify({token})})).ok;
  } catch (error) {}
  if (ok) location.reload();
  else note.textContent = "This invitation link did not work. Open it once more, or ask for " +
                          "a new one.";
})();
</script>
"""


def sign_in_page(invite_path: str | None = None) -> str:
    """The page for a visitor who is not signed in. With ``invite_path`` it also signs in a
    visitor whose link carries an invitation (see :class:`Access`)."""
    if not invite_path:
        return SIGN_IN_PAGE
    script = INVITED.replace("JOIN", json.dumps(invite_path))
    return SIGN_IN_PAGE.replace("</body>", script + "</body>")


def _plane(arr, axes):
    """2-D real array from a FieldMonitor component on a plane, first frequency."""
    a = np.asarray(arr.values)
    a = a[..., 0] if a.ndim == 4 else a
    keep = ["xyz".index(ax) for ax in axes]
    drop = [i for i in range(3) if i not in keep]
    a = a.take(0, axis=drop[0])
    step = max(1, int(np.ceil(max(a.shape) / FIELD_MAX)))
    a = a[::step, ::step]
    coords = [np.asarray(getattr(arr, ax).values)[::step].tolist() for ax in axes]
    return a, coords


def extract(name: str, sim, data) -> dict:
    """The spectra and the field plane a template asks for, as JSON-friendly lists."""
    out_spec = tpl.TEMPLATES[name]["outputs"]
    spectra = {}
    for s in out_spec["spectra"]:
        mon = data[s["monitor"]]
        if s["kind"] == "flux":
            f = np.asarray(mon.flux.f.values)
            v = np.asarray(mon.flux.values, dtype=float)
        else:
            amps = mon.amps.sel(direction="+", mode_index=0)
            f = np.asarray(amps.f.values)
            v = np.abs(np.asarray(amps.values)) ** 2
        spectra[s["monitor"]] = {"wavelength_um": (2.99792458e14 / f).tolist(), "value": v.ravel().tolist()}
    fs = out_spec["field"]
    comp, axes = fs["component"], fs["axes"]
    field, coords = _plane(getattr(data[fs["monitor"]], comp), axes)
    return {"spectra": spectra, "field": {"component": comp, "axes": axes, "coords": coords,
                                          "re": np.real(field).round(6).tolist(),
                                          "abs": np.abs(field).round(6).tolist()}}


def _solve(sim, task_name: str):
    import openem

    return openem.run(sim, task_name=task_name, verbose=False)


class Jobs:
    """The runs of the scene builder: one worker thread, so only one simulation is solved at a
    time (the lock is shared with the runs of the chat page).

    Args:
        max_cells: Largest grid a run may have.
        max_seconds: Longest a run may take once it has started; None for no limit. As for the
            chat page, only the numpy solver reports its steps, so only it can be stopped.
        solve: ``solve(sim, task_name) -> data``; by default :func:`openem.run`.
    """

    def __init__(self, max_cells: int = MAX_CELLS, max_seconds: float | None = None, solve=None):
        self.max_cells = max_cells
        self.max_seconds = max_seconds
        self.solve = solve or _solve
        self.q: queue.Queue = queue.Queue()
        self.state: dict[str, dict] = {}
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, name, params) -> str:
        values = tpl.validate(name, params)
        job = uuid.uuid4().hex[:12]
        self.state[job] = {"state": "queued"}
        self.q.put((job, name, values))
        return job

    def _loop(self):
        while True:
            job, name, values = self.q.get()
            self.state[job] = {"state": "running", "started": time.time()}
            try:
                sim = tpl.build(name, values)
                cells = int(np.prod(sim.grid.num_cells))
                if cells > self.max_cells:
                    raise tpl.TemplateError(f"{cells:,} cells is above the {self.max_cells:,} cell "
                                            "limit of the web interface")
                from openem.nb import solve_worker

                t0 = time.time()
                with GPU:
                    began = time.time()

                    def watch(step, steps, _job=job, _began=began):
                        self.state[_job] = {"state": "running", "started": _began,
                                            "step": int(step), "steps": int(steps)}
                        if self.max_seconds is not None and time.time() - _began > self.max_seconds:
                            raise chat_runs.RunStopped(
                                f"stopped after {self.max_seconds / 60:g} minutes, the longest a "
                                "run may take on this server: a coarser grid makes it fit")

                    solve_worker.on_progress = watch
                    try:
                        data = self.solve(sim, f"ui-{name}-{job[:6]}")
                    finally:
                        solve_worker.on_progress = None
                res = extract(name, sim, data)
                res.update(state="done", cells=cells, seconds=round(time.time() - t0, 2))
                self.state[job] = res
            except chat_runs.RunStopped as exc:
                self.state[job] = {"state": "error", "error": f"the run was {exc}"}
            except Exception as exc:  # report every failure to the page instead of dying
                self.state[job] = {"state": "error", "error": f"{type(exc).__name__}: {exc}",
                                   "trace": traceback.format_exc(limit=3)}


def _studio_path(path: str) -> bool:
    return path == "/api/studio" or path == "/api/projects" or path.startswith("/api/projects/")


class Handler(http.server.SimpleHTTPRequestHandler):
    jobs: Jobs
    studio: Studio
    port: int
    access: Access
    nodes: compute.Nodes | None = None

    def _node(self) -> None:
        """A request of a compute node: let in by its token, not by a sign-in. It has to name
        this server like every other request, on this machine or through the proxy."""
        if self.nodes is None:
            return self._json(404, {"error": "not found"})
        hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"} | self.access.hosts
        if self.headers.get("Host") not in hosts:
            return self._json(403, {"error": "forbidden host"})

        def read(limit: int):
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return None
            return self.rfile.read(n) if 0 <= n <= limit else None

        self._json(*self.nodes.handle(self.path, self.headers, read))

    def _refused(self, verdict: tuple[int, str]) -> None:
        """Answer a request that :class:`Access` turned away: JSON for the API, and for a page
        that needs a sign-in, a page that says so."""
        code, reason = verdict
        if code == 401 and self.command == "GET" and "/api/" not in self.path:
            body = sign_in_page(self.access.invite_path).encode()
            self.send_response(401)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        self._json(code, {"error": reason})

    def send_header(self, keyword, value):
        if keyword.lower() == "cache-control":
            self._cache_header = True
        super().send_header(keyword, value)

    def end_headers(self):
        # The pages and their scripts are the only answers that come here without the header.
        # The browser asks for them again every time, so that an update of OpenEM shows at once.
        # Behind a reverse proxy nothing may be kept by a cache on the way (a proxy, a CDN)
        # either: what a signed-in visitor was sent must not be handed to somebody else.
        if not getattr(self, "_cache_header", False):
            super().send_header("Cache-Control",
                                "private, no-store" if self.access.origins else "no-cache")
        self._cache_header = False
        super().end_headers()

    def _json(self, code: int, obj) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        verdict = self.access.check(self.headers, post=False)
        if verdict:
            return self._refused(verdict)
        if self.path == "/api/health":
            from importlib.metadata import PackageNotFoundError, version

            from openem import knobs
            try:
                v = version("openem")
            except PackageNotFoundError:
                v = "source"
            return self._json(200, {"ok": True, "version": v, "studio": True,
                                    "engine": knobs.env("ENGINE")})
        if self.path == "/api/templates":
            return self._json(200, tpl.TEMPLATES)
        if self.path.startswith("/api/result/"):
            return self._json(200, self.jobs.state.get(self.path.rsplit("/", 1)[-1], {"state": "unknown"}))
        path = self.path.split("?", 1)[0]
        parts = path.split("/")
        if (len(parts) == 8 and parts[1:3] == ["api", "projects"]
                and (parts[4], parts[6]) == ("runs", "files")):
            return self._file(parts[3], parts[5], parts[7])
        if _studio_path(path):
            return self._json(*self.studio.handle("GET", path))
        return super().do_GET()

    def _file(self, project: str, run: str, name: str) -> None:
        """A result file of a run, as a download."""
        try:
            data = self.studio.file(project, run, name).read_bytes()
        except StoreError as exc:
            return self._json(404, {"error": str(exc)})
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_HEAD(self):  # noqa: N802
        verdict = self.access.check(self.headers, post=False)
        if verdict:
            self.send_response(verdict[0])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        return super().do_HEAD()

    def do_POST(self):  # noqa: N802
        if self.path.startswith("/api/nodes/"):
            return self._node()
        verdict = self.access.check(self.headers, post=True)
        if verdict:
            return self._refused(verdict)
        studio = _studio_path(self.path)
        if self.path != "/api/run" and not studio:
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > (65536 if not studio else importing.MAX_BYTES if self.path.endswith("/import") else MAX_BODY):
                return self._json(413, {"error": "the request is too large"})
            req = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(req, dict):
                raise ValueError("the request must be a JSON object")
            if studio:
                return self._json(*self.studio.handle("POST", self.path, req))
            return self._json(200, {"job": self.jobs.submit(str(req.get("template")), dict(req.get("params") or {}))})
        except (tpl.TemplateError, ValueError, TypeError) as exc:
            return self._json(400, {"error": str(exc)})

    def log_message(self, fmt, *args):  # keep the terminal quiet except for API calls
        if "/api/" in (str(args[0]) if args else ""):      # an error is logged with its code first
            super().log_message(fmt, *args)


def find_site() -> pathlib.Path:
    """The site/ directory of a source checkout (the package itself does not ship the pages)."""
    site = pathlib.Path(__file__).resolve().parents[2] / "site"
    if not (site / "build.html").exists():
        raise SystemExit("openem serve needs the site/ directory of a source checkout: "
                         "git clone the repository and pip install -e it")
    return site


def make_server(port: int = 8765, site: pathlib.Path | None = None, data="openem_projects",
                model=None, runner=None, public_origins=(), auth_url: str | None = None,
                invite_path: str | None = None,
                max_cells: int | None = None, max_minutes: float | None = None,
                node_token_file=None, node_max_cells: int | None = None,
                node_max_minutes: float | None = None) -> http.server.ThreadingHTTPServer:
    """The server, not yet serving.

    Args:
        port: Port on 127.0.0.1; 0 picks a free one.
        model, runner: Replace the language model and the solver of the chat page (see
            :class:`openem.ui.api.Studio`).
        public_origins, auth_url, invite_path: For use behind a reverse proxy, see
            :class:`Access`.
        max_cells: Largest grid a run may have, absorber included (default :data:`MAX_CELLS`).
        max_minutes: Longest a run may take; it is stopped after that. Only the numpy solver
            (``OPENEM_ENGINE=cpu``) can be stopped, so with the GPU solver this is refused.
        node_token_file: File with the secret of the compute nodes; with it the runs of the
            chat page may go to them (:mod:`openem.ui.nodes`).
        node_max_cells, node_max_minutes: Largest grid and longest solving time of a run on a
            compute node (defaults: those of :class:`openem.ui.nodes.Nodes`).
    """
    from openem import knobs

    if max_minutes is not None and knobs.env("ENGINE") != "cpu":
        raise ValueError("a time limit for runs needs the numpy solver (OPENEM_ENGINE=cpu): the "
                         "GPU solver cannot be stopped in the middle of a run")
    nodes = None
    if node_token_file is not None:
        try:
            token = pathlib.Path(node_token_file).read_text()
        except OSError as exc:
            raise ValueError(f"the token file of the compute nodes cannot be read: {exc}") from None
        limits = {"max_cells": node_max_cells,
                  "max_seconds": None if node_max_minutes is None else 60.0 * node_max_minutes}
        nodes = compute.Nodes(token, **{k: v for k, v in limits.items() if v is not None})
    site = site or find_site()
    if not (site / "data" / "templates.json").exists():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(site.parent / "tools" / "gen_site_data.py")], check=True)

    class Bound(Handler):
        pass

    cells = MAX_CELLS if max_cells is None else int(max_cells)
    Bound.jobs = Jobs(cells, None if max_minutes is None else 60.0 * max_minutes)
    Bound.studio = Studio(data, model=model, gpu=GPU, runner=runner, max_cells=cells,
                          max_seconds=None if max_minutes is None else 60.0 * max_minutes,
                          nodes=nodes)
    Bound.nodes = nodes
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), partial(Bound, directory=str(site)))
    Bound.port = httpd.server_address[1]
    Bound.access = Access(Bound.port, public_origins, auth_url, invite_path=invite_path)
    httpd.studio, httpd.access, httpd.nodes = Bound.studio, Bound.access, nodes
    return httpd


def banner(httpd) -> str:
    """What ``openem serve`` prints when it starts: the addresses and where things are kept."""
    from openem import knobs
    from openem.ui import assistant

    port = httpd.server_address[1]
    cfg = assistant.settings()
    if cfg is None:
        model = "none (set OPENEM_LLM_MODEL to turn the chat on)"
    elif cfg["provider"] == "codex":
        model = (f"{cfg['model'] or 'its own choice of model'} through the Codex command-line "
                 "tool and its login")
    elif cfg["provider"] == "command":
        model = f"{cfg['label']} through the command in OPENEM_LLM_COMMAND"
    else:
        model = f"{cfg['model']} at {cfg['base_url']}"
    studio = httpd.studio
    limit = f"{studio.max_cells:,} cells"
    if studio.max_seconds is not None:
        limit += f", {studio.max_seconds / 60:g} minutes"
    lines = ["OpenEM local interface (Ctrl+C to stop)",
             f"  chat and run:   http://127.0.0.1:{port}/chat.html",
             f"  scene builder:  http://127.0.0.1:{port}/build.html",
             f"  projects in:    {studio.store.root}",
             f"  language model: {model}",
             f"  solver:         {knobs.env('ENGINE')}; a run may have up to {limit}"]
    if httpd.access.origins:
        lines.append(f"  also served at: {', '.join(sorted(httpd.access.origins))} through a reverse "
                     f"proxy, to visitors signed in according to {httpd.access.auth_url}")
    if httpd.access.invite_path:
        lines.append("  invitations:    a link to a page that ends in #token=... signs the "
                     f"visitor in at {httpd.access.invite_path} of the site")
    if httpd.nodes is not None:
        lines.append(f"  compute nodes:  take runs of up to {httpd.nodes.max_cells:,} cells and "
                     f"{httpd.nodes.max_seconds / 60:g} minutes of solving (openem node)")
    return "\n".join(lines)


def serve(port: int = 8765, site: pathlib.Path | None = None, data="openem_projects",
          **options) -> None:
    """Start the server and serve until interrupted; ``options`` as for :func:`make_server`."""
    from openem.ui import assistant

    try:
        httpd = make_server(port, site, data, **options)
    except ValueError as exc:
        raise SystemExit(f"openem serve: {exc}") from None
    try:
        text = banner(httpd)                   # reads the settings of the language model
    except assistant.ModelError as exc:
        httpd.server_close()
        raise SystemExit(f"openem serve: {exc}") from None
    print(text, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
