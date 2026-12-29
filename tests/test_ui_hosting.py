# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The interface on a machine that a group shares: who may use the server when it sits behind a
reverse proxy, the limits of a run, stopping a run, and one small antenna from end to end on the
numpy solver, which is what such a machine runs when it has no GPU."""

import copy
import http.server
import json
import socket
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from openem import antennas
from openem.ui import server, studio
from openem.ui.api import Studio

PUBLIC = "https://lab.example.org"
HOST = "lab.example.org"


# ---------------------------------------------------------------------------------------------
# Who may use the server
# ---------------------------------------------------------------------------------------------

@pytest.fixture
def sign_in():
    """Stand-in for the site the proxy belongs to: it knows one sign-in cookie."""
    class Handler(http.server.BaseHTTPRequestHandler):
        asked = 0

        def do_GET(self):  # noqa: N802
            type(self).asked += 1
            known = "sid=good" in (self.headers.get("Cookie") or "")
            body = json.dumps({"user": {"name": "Ann", "role": "member"} if known else None}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/api/bootstrap", Handler
    httpd.shutdown()
    httpd.server_close()


def test_who_may_use_the_server(sign_in):
    url, handler = sign_in
    acc = server.Access(8765, [PUBLIC], url)
    json_type = {"Content-Type": "application/json"}
    # on this machine: as without a proxy
    assert acc.check({"Host": "127.0.0.1:8765"}, post=False) is None
    assert acc.check({"Host": "localhost:8765", "Origin": "http://localhost:8765", **json_type},
                     post=True) is None
    assert acc.check({"Host": "127.0.0.1:8765", "Origin": "http://evil.example", **json_type},
                     post=True)[0] == 403
    # through the proxy: the host of the public origin, and a visitor who is signed in
    good = {"Host": HOST, "Cookie": "sid=good", "X-Forwarded-For": "203.0.113.9"}
    assert acc.check(good, post=False) is None
    assert acc.user(good) == {"name": "Ann"}
    assert acc.check({"Host": HOST}, post=False) == (401, "sign in first")
    assert acc.check({"Host": HOST, "Cookie": "sid=other"}, post=False)[0] == 401
    assert acc.check({"Host": "elsewhere.example", "Cookie": "sid=good"}, post=False)[0] == 403
    # a request that names this machine but carries a proxy's header did not start here
    assert acc.check({"Host": "127.0.0.1:8765", "X-Forwarded-For": "203.0.113.9"},
                     post=False)[0] == 403
    # a POST has to come from a page of the public origin, as JSON
    assert acc.check({**good, **json_type, "Origin": PUBLIC}, post=True) is None
    assert acc.check({**good, **json_type}, post=True)[0] == 403
    assert acc.check({**good, **json_type, "Origin": "https://evil.example"}, post=True)[0] == 403
    assert acc.check({**good, **json_type, "Origin": "http://127.0.0.1:8765"}, post=True)[0] == 403
    assert acc.check({**good, "Origin": PUBLIC, "Content-Type": "text/plain"}, post=True)[0] == 403
    assert acc.check({"Host": HOST, **json_type, "Origin": PUBLIC}, post=True)[0] == 401
    # the answer about a cookie is remembered for a while
    asked = handler.asked
    for _ in range(5):
        assert acc.check(good, post=False) is None
    assert handler.asked == asked

    # without a public origin nothing but this machine is served
    assert server.Access(8765).check(good, post=False) == (403, "forbidden host")


def test_nobody_gets_in_when_the_sign_in_cannot_be_asked():
    with socket.socket() as s:                       # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    acc = server.Access(8765, [PUBLIC], f"http://127.0.0.1:{port}/api/bootstrap")
    assert acc.check({"Host": HOST, "Cookie": "sid=good"}, post=False) == (401, "sign in first")


def test_a_public_origin_needs_a_sign_in_check_on_this_machine(sign_in):
    url, _ = sign_in
    for bad in ({"public_origins": [PUBLIC]},                                  # open to everybody
                {"public_origins": [PUBLIC + "/openem"], "auth_url": url},     # an origin has no path
                {"public_origins": [HOST], "auth_url": url},                   # nor lacks a scheme
                {"public_origins": [PUBLIC], "auth_url": "https://accounts.example.org/me"}):
        with pytest.raises(ValueError):
            server.Access(8765, **bad)


def test_a_link_with_an_invitation_signs_the_visitor_in_at_the_site(tmp_path, sign_in,
                                                                     monkeypatch):
    """With an invite path, the page that asks for the sign-in hands the token of the link to
    that path of the site; without one it has no script at all."""
    url, _ = sign_in
    assert "<script" not in server.sign_in_page() and "signed-in members" in server.sign_in_page()
    page = server.sign_in_page("/api/join")
    assert page.count("<script>") == 1 and 'fetch("/api/join", {method: "POST"' in page
    assert 'get("token")' in page and "history.replaceState" in page and "JOIN" not in page
    for bad in ("api/join", "//other.example.org/join", "https://other.example.org/join",
                "/a b", '/a"b', "/a?b=1", "/</script>", ""):
        with pytest.raises(ValueError, match="invite-path"):
            server.Access(8765, [PUBLIC], url, invite_path=bad)
    with pytest.raises(ValueError, match="invite-path"):
        server.Access(8765, invite_path="/api/join")           # no sign-in to invite to
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    httpd = server.make_server(0, _site(tmp_path), tmp_path / "projects", runner=_nothing,
                               public_origins=[PUBLIC], auth_url=url, invite_path="/api/join")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        assert "#token=" in server.banner(httpd) and "/api/join" in server.banner(httpd)
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/chat.html",
                                     headers={"Host": HOST, "X-Forwarded-For": "203.0.113.9"})
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(req, timeout=30)
        assert refused.value.code == 401
        assert b'fetch("/api/join"' in refused.value.read()
    finally:
        httpd.shutdown()
        httpd.server_close()


def _site(tmp_path):
    site = tmp_path / "site"
    (site / "data").mkdir(parents=True, exist_ok=True)
    (site / "data" / "templates.json").write_text("{}")
    (site / "chat.html").write_text("<!doctype html><title>chat</title>")
    return site


def _nothing(description, folder, progress):
    return {"cells": 1, "time_steps": 1, "seconds": 0.0}


def test_behind_a_proxy_pages_and_requests_need_the_sign_in(tmp_path, sign_in, monkeypatch):
    url, _ = sign_in
    monkeypatch.delenv("OPENEM_ENGINE", raising=False)
    with pytest.raises(ValueError, match="OPENEM_ENGINE=cpu"):          # the GPU solver cannot stop
        server.make_server(0, _site(tmp_path), tmp_path / "p0", runner=_nothing, max_minutes=5)
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    httpd = server.make_server(0, _site(tmp_path), tmp_path / "projects", runner=_nothing,
                               public_origins=[PUBLIC], auth_url=url, max_cells=2_000_000,
                               max_minutes=5)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def ask(method, path, body=None, cookie="sid=good", **headers):
        """A request the way the proxy hands it on."""
        headers = {"Host": HOST, "X-Forwarded-For": "203.0.113.9", **headers}
        if cookie:
            headers["Cookie"] = cookie
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                     headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.headers.get("Content-Type"), r.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers.get("Content-Type"), exc.read()

    try:
        text = server.banner(httpd)
        assert PUBLIC in text and "2,000,000 cells, 5 minutes" in text and "cpu" in text
        # not signed in: a page that says so for a page, JSON for the API, nothing for a HEAD
        code, kind, body = ask("GET", "/chat.html", cookie=None)
        assert code == 401 and kind.startswith("text/html") and b"signed-in members" in body
        code, kind, body = ask("GET", "/api/projects", cookie="sid=other")
        assert code == 401 and json.loads(body) == {"error": "sign in first"}
        assert ask("HEAD", "/chat.html", cookie=None)[0] == 401
        assert ask("GET", "/api/health", cookie=None)[0] == 401
        # signed in
        assert b"<title>chat</title>" in ask("GET", "/chat.html")[2]
        assert ask("HEAD", "/chat.html")[0] == 200
        assert ask("GET", "/favicon.ico")[0] == 404           # a file that is not there: an answer
        assert json.loads(ask("GET", "/api/health")[2])["engine"] == "cpu"
        info = json.loads(ask("GET", "/api/studio")[2])
        assert (info["engine"], info["max_cells"], info["max_minutes"]) == ("cpu", 2_000_000, 5.0)
        code, _, body = ask("POST", "/api/projects", {"title": "shared"}, Origin=PUBLIC)
        assert code == 200 and json.loads(body)["project"]["title"] == "shared"
        assert ask("POST", "/api/projects", {"title": "x"})[0] == 403                  # no Origin
        assert ask("POST", "/api/projects", {"title": "x"}, Origin="https://evil.example")[0] == 403
        assert len(json.loads(ask("GET", "/api/projects")[2])["projects"]) == 1
        # nothing may be kept by a cache between the server and the visitor: every answer of a
        # server with a public origin says so, pages and scripts included
        for path, cookie in (("/chat.html", "sid=good"), ("/chat.html", None), ("/api/studio", "sid=good"),
                             ("/api/projects", None)):
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={
                "Host": HOST, "X-Forwarded-For": "203.0.113.9", **({"Cookie": cookie} if cookie else {})})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    kept = r.headers.get_all("Cache-Control")
            except urllib.error.HTTPError as exc:
                kept = exc.headers.get_all("Cache-Control")
            assert kept is not None and len(kept) == 1 and "no-store" in kept[0], (path, cookie, kept)
        # and on the machine itself the server answers as it always did
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=30) as r:
            assert json.loads(r.read())["ok"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------------------------
# Limits of a run, and stopping one
# ---------------------------------------------------------------------------------------------

def _slow(description, folder, progress):
    """A solver that reports a step every few milliseconds, for a few seconds."""
    progress("meshing")
    for step in range(400, 400 * 1500, 400):
        progress("solving", step, 600_000)
        time.sleep(0.004)
    return {"cells": 1, "time_steps": 1, "seconds": 0.0}


def _app(tmp_path, monkeypatch, runner=_slow, cells=5000, **limits):
    monkeypatch.setattr(studio, "preview",
                        lambda description: {"report": {"total_cells_with_absorber": cells}})
    app = Studio(tmp_path, model=lambda messages, tools: {"role": "assistant", "content": ""},
                 runner=runner, **limits)
    pid = app.handle("POST", "/api/projects", {"title": "t"})[1]["project"]["id"]
    code, _ = app.handle("POST", f"/api/projects/{pid}/description", {"description": {"title": "t"}})
    assert code == 200
    return app, pid


def _status(app, pid, run):
    return app.handle("GET", f"/api/projects/{pid}/runs/{run}")[1]["status"]


def _until(test, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        out = test()
        if out:
            return out
        time.sleep(0.005)
    raise AssertionError("it did not happen in time")


def test_a_grid_above_the_limit_is_not_run(tmp_path, monkeypatch):
    app, pid = _app(tmp_path, monkeypatch, cells=5000, max_cells=4000)
    code, out = app.handle("POST", f"/api/projects/{pid}/runs")
    assert code == 400 and "5,000 cells is above the limit of this server (4,000 cells)" in out["error"]
    assert app.handle("GET", f"/api/projects/{pid}")[1]["runs"] == []


def test_a_run_is_not_started_on_a_nearly_full_disk(tmp_path, monkeypatch):
    from collections import namedtuple

    from openem.ui import api

    app, pid = _app(tmp_path, monkeypatch)
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(api.shutil, "disk_usage", lambda path: usage(40e9, 39.4e9, 0.6e9))
    code, out = app.handle("POST", f"/api/projects/{pid}/runs")
    assert code == 400 and "has 0.6 GB left and a run is not started below 1 GB" in out["error"]
    assert app.handle("GET", f"/api/projects/{pid}")[1]["runs"] == []
    monkeypatch.setattr(api.shutil, "disk_usage", lambda path: usage(40e9, 30e9, 10e9))
    assert app.handle("POST", f"/api/projects/{pid}/runs")[0] == 200


def test_a_run_of_the_scene_builder_has_the_same_limits(monkeypatch):
    from openem.nb import solve_worker
    from openem.ui import server

    class _Sim:
        class grid:
            num_cells = (10, 10, 50)

    def solve(sim, task_name):
        for step in range(400, 400_000, 400):
            solve_worker.on_progress(step, 400_000)
            time.sleep(0.004)
        return {}

    monkeypatch.setattr(server.tpl, "validate", lambda name, params: params)
    monkeypatch.setattr(server.tpl, "build", lambda name, values: _Sim)
    monkeypatch.setattr(server, "extract", lambda name, sim, data: {"spectra": []})

    jobs = server.Jobs(max_cells=6000, max_seconds=0.05, solve=solve)
    job = jobs.submit("slab", {})
    st = _until(lambda: (lambda s: s if s.get("step") else None)(jobs.state[job]))
    assert st["state"] == "running" and st["steps"] == 400_000
    st = _until(lambda: (lambda s: s if s["state"] == "error" else None)(jobs.state[job]))
    assert st["error"].startswith("the run was stopped after 0.000833333 minutes, the longest a run")
    assert solve_worker.on_progress is None

    small = server.Jobs(max_cells=4000, solve=solve)                       # 5,000 cells: too many
    job = small.submit("slab", {})
    st = _until(lambda: (lambda s: s if s["state"] == "error" else None)(small.state[job]))
    assert "5,000 cells is above the 4,000 cell limit" in st["error"]

    quick = server.Jobs(solve=lambda sim, task_name: {})                   # no limit: runs through
    job = quick.submit("slab", {})
    st = _until(lambda: (lambda s: s if s["state"] == "done" else None)(quick.state[job]))
    assert st["cells"] == 5000 and st["spectra"] == []


def test_a_run_shows_its_steps_and_can_be_stopped(tmp_path, monkeypatch):
    app, pid = _app(tmp_path, monkeypatch)
    run = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    queued = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]        # waits for the first
    st = _until(lambda: (lambda s: s if s.get("step") else None)(_status(app, pid, run)))
    assert st["state"] == "running" and st["phase"] == "solving" and st["steps"] == 600_000
    assert st["step"] % 400 == 0
    assert _status(app, pid, queued)["state"] == "queued"
    assert app.handle("GET", f"/api/projects/{pid}/runs/{run}/stop")[0] == 400
    assert app.handle("POST", f"/api/projects/{pid}/runs/{queued}/stop") == (200, {"run": queued, "stopping": True})
    assert app.handle("POST", f"/api/projects/{pid}/runs/{run}/stop")[0] == 200
    st = _until(lambda: (lambda s: s if s["state"] == "error" else None)(_status(app, pid, run)))
    assert st["error"] == "the run was stopped on request" and st["stopped"] is True
    assert "step" not in st and "phase" not in st and "trace" not in st
    st = _until(lambda: (lambda s: s if s["state"] == "error" else None)(_status(app, pid, queued)))
    assert st["error"] == "the run was stopped before it started"
    # a run that has ended cannot be stopped, and neither can one that does not exist
    assert app.handle("POST", f"/api/projects/{pid}/runs/{run}/stop")[0] == 400
    assert app.handle("POST", f"/api/projects/{pid}/runs/run-999/stop")[0] == 404


def test_a_run_that_takes_too_long_is_stopped(tmp_path, monkeypatch):
    app, pid = _app(tmp_path, monkeypatch, max_seconds=0.05)
    run = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    st = _until(lambda: (lambda s: s if s["state"] == "error" else None)(_status(app, pid, run)))
    assert "the longest a run may take on this server" in st["error"] and st["stopped"] is True
    assert st["finished"] - st["started"] < 5


# ---------------------------------------------------------------------------------------------
# One small antenna from end to end on the numpy solver
# ---------------------------------------------------------------------------------------------

def small_patch():
    """The patch antenna of the built-in form on a mesh far too coarse to be accurate, so that
    the numpy solver takes seconds: what is checked is the path, not the antenna."""
    d = copy.deepcopy(antennas.patch_antenna(2.45e9, 4.4, 1.6e-3)["description"])
    d["frequency"]["points"] = 41
    d["mesh"] = {"cells_per_wavelength": 8, "min_cells": {"substrate": [0, 0, 1], "patch": [6, 6, 0]}}
    d["domain"] = {"padding": 12.0}
    d["run"] = {"time": "auto", "shutoff": 1e-3}
    return d


def test_a_small_antenna_from_end_to_end_on_the_numpy_solver(tmp_path, monkeypatch):
    pytest.importorskip("tidy3d")
    from openem.nb import backend, solve_worker

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setattr(backend, "WORK_DIR", backend.WORK_DIR)       # studio.run moves it
    app = Studio(tmp_path, model=lambda messages, tools: {"role": "assistant", "content": ""},
                 max_cells=200_000, max_seconds=600)
    pid = app.handle("POST", "/api/projects", {"title": "small"})[1]["project"]["id"]
    code, out = app.handle("POST", f"/api/projects/{pid}/description", {"description": small_patch()})
    assert code == 200, out
    cells = out["preview"]["report"]["total_cells_with_absorber"]
    assert 5_000 < cells < 200_000
    run = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    seen = []

    def ended():
        st = _status(app, pid, run)
        if st.get("step"):
            seen.append((st["step"], st["steps"]))
        return st if st["state"] in ("done", "error") else None

    st = _until(ended, seconds=600)
    assert st["state"] == "done", st
    assert st["cells"] == cells and st["time_steps"] > 1000
    assert seen and all(0 < step <= steps == st["time_steps"] for step, steps in seen)
    assert solve_worker.on_progress is None
    res = app.handle("GET", f"/api/projects/{pid}/runs/{run}")[1]["results"]
    s11 = np.asarray(res["s"][0]["db"])
    assert res["driven"] == ["feed"] and len(s11) == 41 and np.all(np.isfinite(s11))
    assert s11.max() <= 0.05 and s11.min() < -1.0          # passive, and the patch takes power in
    assert res["files"] == ["ports.npz", "result.s1p"]
