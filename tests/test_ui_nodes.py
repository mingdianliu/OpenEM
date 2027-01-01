# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Compute nodes: which runs a server hands to another machine, how a node is let in, and a run
that goes to a node and comes back with its files. The solver is a stand-in throughout."""

import json
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from openem.ui import nodes, server, studio
from openem.ui.api import Studio

TOKEN = "a-secret-of-thirty-two-characters"


def _report(cells, steps=1000):
    return {"report": {"total_cells_with_absorber": cells, "time_steps": steps, "runs": 1}}


def _files(description, folder, progress):
    """A solver that writes the files of a run with one port."""
    progress("meshing")
    (folder / "description.json").write_text(json.dumps(description))
    (folder / "setup.json").write_text(json.dumps({"notes": [], "warnings": []}))
    (folder / "monitors.json").write_text("[]")
    (folder / "ports.npz").write_bytes(bytes(range(256)) * 40)
    (folder / "work").mkdir()
    (folder / "work" / "fields.bin").write_bytes(b"not a result file")
    progress("solving", 400, 1000)
    return {"cells": 5000, "time_steps": 1000, "seconds": 0.25}


def _app(tmp_path, monkeypatch, cells=5000, steps=1000, **options):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(studio, "preview", lambda description: _report(cells, steps))
    farm = nodes.Nodes(TOKEN, max_cells=1_000_000, max_seconds=600.0)
    app = Studio(tmp_path, model=lambda messages, tools: {"role": "assistant", "content": ""},
                 runner=_files, nodes=farm, **options)
    pid = app.handle("POST", "/api/projects", {"title": "t"})[1]["project"]["id"]
    return app, farm, pid


def _describe(app, pid):
    code, out = app.handle("POST", f"/api/projects/{pid}/description",
                           {"description": {"title": "t"}})
    assert code == 200, out


def _status(app, pid, run):
    return app.store.read(pid, "status.json", run=run)     # the stand-in's files are not results


def _until(test, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        out = test()
        if out:
            return out
        time.sleep(0.01)
    raise AssertionError("it did not happen in time")


def _ended(app, pid, run):
    return _until(lambda: (lambda st: st if st["state"] in ("done", "error") else None)(
        _status(app, pid, run)))


# ---------------------------------------------------------------------------------------------
# Where a run goes
# ---------------------------------------------------------------------------------------------

def test_a_run_goes_where_it_is_finished_sooner(tmp_path, monkeypatch):
    # this machine: 1e8 cells times steps a second; the node: 2e9, and 20 s on top of the solving
    app, farm, pid = _app(tmp_path, monkeypatch, max_cells=10_000)
    here_100s, here_1000s = _report(5000, 2_000_000)["report"], _report(5000, 20_000_000)["report"]
    assert app._place(here_100s) == ("here", "")                 # no node is connected
    farm.next_task({"node": "gpu", "ready": True})
    assert farm.outlook() == {"name": "gpu", "wait": 0.0, "rate": 2.0e9}
    assert app._place(here_100s) == ("node", "")                 # 25 s there, 100 s here
    assert app._place(_report(5000, 200_000)["report"]) == ("here", "")      # 10 s here
    farm.next_task({"node": "gpu", "ready": False, "start_seconds": 300})
    assert app._place(here_100s) == ("here", "")                 # the node needs 300 s to start
    assert app._place(here_1000s) == ("node", "")                # worth the wait
    # a time limit of this machine sends what would not fit to the node
    app.max_seconds = 60.0
    assert app._place(here_100s) == ("node", "")
    app.max_seconds = None
    # a grid above the limit of this machine has to go to a node
    assert app._place(_report(50_000)["report"]) == ("node", "")
    where, why = app._place(_report(2_000_000)["report"])
    assert where is None and "above the limit of the compute nodes (1,000,000 cells)" in why
    where, why = app._place(_report(50_000, 40_000_000)["report"])    # 2e12 at 2e9 a second
    assert where is None and "up to 17 minutes on a compute node and 10 minutes" in why
    # what a node cannot take stays here when it fits here
    assert app._place(_report(5000, 400_000_000)["report"]) == ("here", "")


def test_finite_elements_go_by_their_memory_and_time(tmp_path, monkeypatch):
    """A cell of FDTD takes 200 bytes: this machine has 2 MB for a run, the node 200 MB and 10 minutes."""
    def report(memory, seconds):
        return {"solver": "fem", "expected": {
            "gpu": {"memory_bytes": memory, "seconds": seconds},
            "cpu": {"memory_bytes": 10 * memory, "seconds": 100 * seconds}}}
    app, farm, pid = _app(tmp_path, monkeypatch, max_cells=10_000)
    unknown = {"solver": "fem", "expected": None}
    assert app._place(report(1e5, 1)) == ("here", "")                    # no node is connected
    where, why = app._place(report(1e6, 1))
    assert where is None and "0.01 GB of memory is above the limit" in why
    assert "cannot tell how large the run with finite elements gets" in app._place(unknown)[1]
    farm.next_task({"node": "gpu", "ready": True})
    assert app._place(unknown) == ("node", "")
    assert app._place(report(1e5, 0.1)) == ("here", "")                  # 10 s here, 20 s on the node
    assert app._place(report(1e5, 1)) == ("node", "")                    # 100 s and 21 s
    assert app._place(report(1e8, 60)) == ("node", "")
    where, why = app._place(report(1e9, 60))
    assert where is None and "1 GB of memory is above the limit of the compute nodes (0.2 GB" in why
    where, why = app._place(report(1e8, 1200))
    assert where is None and "about 20 minutes on a compute node" in why


def test_finite_elements_on_a_server_without_gmsh(tmp_path, monkeypatch):
    """A server with a limit shows the model without an estimate. It leaves the run to a node, and says why
    it does not start one when none is there."""
    true_preview = studio.preview
    app, farm, pid = _app(tmp_path, monkeypatch, max_cells=10_000)
    monkeypatch.setattr(studio, "preview", true_preview)
    monkeypatch.setitem(sys.modules, "gmsh", None)                     # its import fails
    d = {"frequency": {"min": 2, "max": 4, "points": 5}, "solver": "fem",
         "objects": [{"name": "ball", "shape": "sphere", "center": [0, 0, 0], "radius": 3,
                      "material": "pec"}],
         "ports": [{"name": "a", "center": [0, 0, 4], "size": [0, 1, 2], "voltage_axis": "z"}]}
    code, out = app.handle("POST", f"/api/projects/{pid}/description", {"description": d})
    assert code == 200 and not out["error"]
    assert out["preview"]["report"]["solver"] == "fem" and out["preview"]["report"]["expected"] is None
    code, out = app.handle("POST", f"/api/projects/{pid}/runs")
    assert code == 400 and "no compute node is connected at the moment" in out["error"]

    farm.next_task({"node": "gpu"})
    code, out = app.handle("POST", f"/api/projects/{pid}/runs")
    assert code == 200
    task = _until(lambda: farm.next_task({"node": "gpu"})["task"])
    assert task["description"]["solver"] == "fem"
    farm.file(task["id"], "description.json", 0, json.dumps(task["description"]).encode())
    assert farm.done(task["id"], {"info": {"cells": 5000, "time_steps": 0, "seconds": 2.5}})[0] == 200
    status = _ended(app, pid, out["run"])
    assert (status["state"], status["where"], status["time_steps"]) == ("done", "node", 0)


def test_without_a_node_a_large_grid_is_refused_and_says_why(tmp_path, monkeypatch):
    app, farm, pid = _app(tmp_path, monkeypatch, cells=50_000, max_cells=10_000)
    _describe(app, pid)
    code, out = app.handle("POST", f"/api/projects/{pid}/runs")
    assert code == 400 and "no compute node is connected at the moment" in out["error"]
    assert app.handle("GET", "/api/studio")[1]["nodes"] == {
        "max_cells": 1_000_000, "max_minutes": 10.0, "connected": False}
    farm.next_task({"node": "gpu"})
    assert app.handle("GET", "/api/studio")[1]["nodes"]["connected"] is True


def test_a_node_is_told_when_a_visitor_prepares_a_run_for_it(tmp_path, monkeypatch):
    app, farm, pid = _app(tmp_path, monkeypatch, cells=50_000, max_cells=10_000)
    assert farm.next_task({"node": "gpu", "ready": False, "start_seconds": 300}) == {
        "task": None, "wanted": False}
    _describe(app, pid)                                   # a mesh that is too large for here
    assert farm.next_task({"node": "gpu", "ready": False, "start_seconds": 300}) == {
        "task": None, "wanted": True}


def test_the_speed_of_this_machine_is_learnt_from_its_runs(tmp_path, monkeypatch):
    app, farm, pid = _app(tmp_path, monkeypatch, cells=5000, steps=1000, max_cells=10_000)
    assert app._speed() == 1.0e8
    assert app._speed(4.0e9, 10.0) == 4.0e8               # the first run that was timed
    assert app._speed(2.0e9, 10.0) == 3.0e8               # half way to the next one
    assert json.loads((tmp_path / "speed.json").read_text()) == {"cell_steps_per_second": 3.0e8}
    assert app._speed(1.0e9, 0.5) == 3.0e8                # too short to tell


# ---------------------------------------------------------------------------------------------
# A run on a node
# ---------------------------------------------------------------------------------------------

def test_a_run_on_a_node_shows_its_progress_and_can_be_stopped(tmp_path, monkeypatch):
    app, farm, pid = _app(tmp_path, monkeypatch, cells=50_000, max_cells=10_000)
    farm.next_task({"node": "gpu"})
    _describe(app, pid)
    run = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    st = _until(lambda: (lambda s: s if s.get("phase", "").startswith("waiting") else None)(
        _status(app, pid, run)))
    assert st["state"] == "running" and st["where"] == "node"
    assert st["phase"] == "waiting for a compute node"
    task = farm.next_task({"node": "gpu"})["task"]
    assert task["description"] == {"title": "t"}
    assert farm.next_task({"node": "other"})["task"] is None           # it is handed out once
    assert farm.progress(task["id"], {"phase": "solving", "step": 10, "steps": 50}) == {
        "stop": False}
    st = _until(lambda: (lambda s: s if s.get("step") else None)(_status(app, pid, run)))
    assert (st["phase"], st["step"], st["steps"]) == ("on the compute node gpu: solving", 10, 50)
    assert app.handle("POST", f"/api/projects/{pid}/runs/{run}/stop")[0] == 200
    st = _ended(app, pid, run)
    assert st["state"] == "error" and st["stopped"] and "stopped on request" in st["error"]
    assert farm.progress(task["id"], {"phase": "solving"}) == {"stop": True}
    assert farm.done(task["id"], {"info": {}})[0] == 404        # its answer is not wanted any more


def test_a_node_that_falls_silent_or_fails_ends_the_run_with_the_reason(tmp_path, monkeypatch):
    app, farm, pid = _app(tmp_path, monkeypatch, cells=50_000, max_cells=10_000)
    farm.next_task({"node": "gpu"})
    _describe(app, pid)
    run = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    task = _until(lambda: farm.next_task({"node": "gpu"})["task"])
    assert farm.done(task["id"], {"error": "CUDARuntimeError: out of memory"}) == (200, {})
    st = _ended(app, pid, run)
    assert st["state"] == "error" and st["error"] == "CUDARuntimeError: out of memory"
    monkeypatch.setattr(nodes, "LEASE", 0.3)
    run = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    _until(lambda: farm.next_task({"node": "gpu"})["task"])
    st = _ended(app, pid, run)
    assert st["error"] == "the compute node (gpu) stopped answering"
    monkeypatch.setattr(nodes, "WAIT", 0.3)
    run = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    assert "no compute node took the run" in _ended(app, pid, run)["error"]


def test_only_the_result_files_of_a_run_are_taken_in_order(tmp_path, monkeypatch):
    app, farm, pid = _app(tmp_path, monkeypatch, cells=50_000, max_cells=10_000)
    farm.next_task({"node": "gpu"})
    _describe(app, pid)
    run = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    task = _until(lambda: farm.next_task({"node": "gpu"})["task"])["id"]
    for name in ("status.json", "../x.npz", "work/fields.bin", "chat.jsonl", "result.s1p.sh", ""):
        assert farm.file(task, name, 0, b"x")[0] == 400, name
    assert farm.file(task, "ports.npz", 0, b"abc") == (200, {"size": 3})
    assert farm.file(task, "ports.npz", 0, b"abc")[0] == 409           # sent twice
    assert farm.file(task, "ports.npz", 7, b"abc")[1]["size"] == 3     # a piece is missing
    assert farm.file(task, "ports.npz", 3, b"de") == (200, {"size": 5})
    with monkeypatch.context() as small:
        small.setattr(nodes, "MAX_FILE", 6)
        assert farm.file(task, "ports.npz", 5, b"fg")[0] == 413
    assert farm.file("0" * 12, "ports.npz", 0, b"x")[0] == 404
    assert farm.done(task, {"info": {"cells": 1, "time_steps": 1, "seconds": 0.1}})[0] == 400
    assert farm.file(task, "description.json", 0, b'{"title": "t"}')[0] == 200
    assert farm.done(task, {"info": {"cells": 1}})[0] == 400
    assert farm.done(task, {"info": {"cells": 7, "time_steps": 9, "seconds": 0.123}}) == (200, {})
    st = _ended(app, pid, run)
    assert (st["state"], st["where"], st["cells"], st["seconds"]) == ("done", "node", 7, 0.12)
    folder = app.store.folder(pid, run)
    assert (folder / "ports.npz").read_bytes() == b"abcde"
    assert not (folder / ".incoming").exists()


# ---------------------------------------------------------------------------------------------
# Over HTTP: the token, and a node program from end to end
# ---------------------------------------------------------------------------------------------

def _site(tmp_path):
    site = tmp_path / "site"
    (site / "data").mkdir(parents=True, exist_ok=True)
    (site / "data" / "templates.json").write_text("{}")
    (site / "chat.html").write_text("<!doctype html><title>chat</title>")
    return site


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(studio, "preview", lambda description: _report(50_000))
    secret = tmp_path / "node.token"
    secret.write_text(TOKEN + "\n")
    httpd = server.make_server(0, _site(tmp_path), tmp_path / "projects", runner=_files,
                               model=lambda messages, tools: {"role": "assistant", "content": ""},
                               max_cells=10_000, node_token_file=secret, node_max_cells=1_000_000)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _post(url, body, **headers):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    kind = "application/octet-stream" if isinstance(body, bytes) else "application/json"
    req = urllib.request.Request(url, data=data, headers={"Content-Type": kind, **headers})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def test_a_node_is_let_in_by_the_token_and_by_nothing_else(served, tmp_path):
    httpd, url = served
    key = {"Authorization": "Bearer " + TOKEN}
    assert _post(url + "/api/nodes/next", {"node": "gpu"}, **key) == (
        200, {"task": None, "wanted": False})
    assert _post(url + "/api/nodes/next", {"node": "gpu"})[0] == 401
    assert _post(url + "/api/nodes/next", {"node": "gpu"}, Authorization="Bearer wrong")[0] == 401
    assert _post(url + "/api/nodes/next", {"node": "gpu"}, Authorization=TOKEN)[0] == 401
    assert _post(url + "/api/nodes/next", {"node": "gpu"}, Cookie="sid=good")[0] == 401
    assert _post(url + "/api/nodes/next", {"node": "gpu"}, Host="elsewhere.example",
                 **key)[0] == 403
    assert _post(url + "/api/nodes/next", b"{}", **key)[0] == 400              # not sent as JSON
    assert _post(url + "/api/nodes/next", {"rate": -1}, **key)[0] == 400
    assert _post(url + "/api/nodes/other", {}, **key)[0] == 404
    piece = url + "/api/nodes/tasks/" + "0" * 12 + "/files/ports.npz"
    assert _post(piece + "?offset=0", b"x", **key)[0] == 404
    assert _post(piece, b"x", **key)[0] == 400
    # the token opens nothing but the requests of a node
    assert _post(url + "/api/projects", {"title": "t"}, Host="elsewhere.example", **key)[0] == 403
    # a server without a token file has no such requests
    plain = server.make_server(0, _site(tmp_path), tmp_path / "plain", runner=_files)
    threading.Thread(target=plain.serve_forever, daemon=True).start()
    try:
        there = f"http://127.0.0.1:{plain.server_address[1]}/api/nodes/next"
        assert _post(there, {"node": "gpu"}, **key)[0] == 404
    finally:
        plain.shutdown()
        plain.server_close()
    with pytest.raises(ValueError, match="at least 20 characters"):
        nodes.Nodes("short")
    with pytest.raises(ValueError, match="cannot be read"):
        server.make_server(0, _site(tmp_path), tmp_path / "p2", node_token_file=tmp_path / "none")


def test_a_run_goes_to_a_node_program_and_comes_back_with_its_files(served, tmp_path):
    httpd, url = served
    app = httpd.studio
    said, leave = [], threading.Event()
    node = threading.Thread(target=nodes.serve, daemon=True, args=(url, TOKEN, "gpu-1"),
                            kwargs={"runner": _files, "work": tmp_path, "poll": 0.05,
                                    "stop": leave, "log": said.append})
    node.start()
    _until(lambda: httpd.nodes.outlook())
    pid = app.handle("POST", "/api/projects", {"title": "t"})[1]["project"]["id"]
    _describe(app, pid)
    run = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    st = _ended(app, pid, run)
    assert st["state"] == "done", st
    assert (st["where"], st["cells"], st["time_steps"], st["seconds"]) == ("node", 5000, 1000, 0.25)
    folder = app.store.folder(pid, run)
    assert sorted(p.name for p in folder.iterdir()) == [
        "description.json", "monitors.json", "ports.npz", "setup.json", "status.json"]
    assert (folder / "ports.npz").read_bytes() == bytes(range(256)) * 40
    assert json.loads((folder / "description.json").read_text()) == {"title": "t"}
    assert any("done, 5,000 cells" in line for line in said)
    # a second run finds the node again, and a failure of its solver is the run's answer
    def broken(description, folder, progress):
        raise RuntimeError("the solver diverged")

    leave.set()
    node.join(30)
    leave = threading.Event()
    threading.Thread(target=nodes.serve, daemon=True, args=(url, TOKEN, "gpu-1"),
                     kwargs={"runner": broken, "work": tmp_path, "poll": 0.05, "stop": leave,
                             "log": said.append}).start()
    _until(lambda: httpd.nodes.outlook())
    run = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    st = _ended(app, pid, run)
    leave.set()
    assert st["state"] == "error" and st["error"] == "RuntimeError: the solver diverged"
