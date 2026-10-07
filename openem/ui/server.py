# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""``openem serve``: the website's pages plus a small JSON API that runs the scene templates on
this machine's GPU.

    GET  /api/health            {"ok": true, "version": ...}
    GET  /api/templates         the template table
    POST /api/run               {"template": "slab", "params": {...}} -> {"job": id}
    GET  /api/result/<id>       {"state": "queued" | "running" | "done" | "error", ...}

It listens on 127.0.0.1 only. Requests are refused unless the Host header names this server
(against DNS rebinding), and a POST must come from the same origin and carry JSON, so a page on
another site cannot drive the local GPU from your browser. Jobs run one at a time.
"""
from __future__ import annotations

import http.server
import json
import pathlib
import queue
import threading
import time
import traceback
import uuid
from functools import partial

import numpy as np

from openem.ui import templates as tpl

MAX_CELLS = 50_000_000
FIELD_MAX = 240          # longest side of the field image sent back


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


class Jobs:
    """One worker thread, so only one simulation holds the GPU at a time."""

    def __init__(self):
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
                if cells > MAX_CELLS:
                    raise tpl.TemplateError(f"{cells:,} cells is above the {MAX_CELLS:,} cell limit of the web interface")
                import openem
                t0 = time.time()
                data = openem.run(sim, task_name=f"ui-{name}-{job[:6]}", verbose=False)
                res = extract(name, sim, data)
                res.update(state="done", cells=cells, seconds=round(time.time() - t0, 2))
                self.state[job] = res
            except Exception as exc:  # report every failure to the page instead of dying
                self.state[job] = {"state": "error", "error": f"{type(exc).__name__}: {exc}",
                                   "trace": traceback.format_exc(limit=3)}


class Handler(http.server.SimpleHTTPRequestHandler):
    jobs: Jobs
    port: int

    def _json(self, code: int, obj) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if not allowed(self.headers, self.port, post=False):
            return self._json(403, {"error": "forbidden host"})
        if self.path == "/api/health":
            from importlib.metadata import PackageNotFoundError, version
            try:
                v = version("openem")
            except PackageNotFoundError:
                v = "source"
            return self._json(200, {"ok": True, "version": v})
        if self.path == "/api/templates":
            return self._json(200, tpl.TEMPLATES)
        if self.path.startswith("/api/result/"):
            return self._json(200, self.jobs.state.get(self.path.rsplit("/", 1)[-1], {"state": "unknown"}))
        return super().do_GET()

    def do_POST(self):  # noqa: N802
        if not allowed(self.headers, self.port, post=True):
            return self._json(403, {"error": "forbidden: same-origin JSON requests only"})
        if self.path != "/api/run":
            return self._json(404, {"error": "not found"})
        try:
            n = min(int(self.headers.get("Content-Length") or 0), 65536)
            req = json.loads(self.rfile.read(n) or b"{}")
            return self._json(200, {"job": self.jobs.submit(str(req.get("template")), dict(req.get("params") or {}))})
        except (tpl.TemplateError, ValueError, TypeError) as exc:
            return self._json(400, {"error": str(exc)})

    def log_message(self, fmt, *args):  # keep the terminal quiet except for API calls
        if "/api/" in (args[0] if args else ""):
            super().log_message(fmt, *args)


def find_site() -> pathlib.Path:
    """The site/ directory of a source checkout (the package itself does not ship the pages)."""
    site = pathlib.Path(__file__).resolve().parents[2] / "site"
    if not (site / "build.html").exists():
        raise SystemExit("openem serve needs the site/ directory of a source checkout: "
                         "git clone the repository and pip install -e it")
    return site


def serve(port: int = 8765, site: pathlib.Path | None = None) -> None:
    site = site or find_site()
    data = site / "data"
    if not (data / "templates.json").exists():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(site.parent / "tools" / "gen_site_data.py")], check=True)
    Handler.jobs, Handler.port = Jobs(), port
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(site)))
    print(f"OpenEM local interface: http://127.0.0.1:{port}/build.html   (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
