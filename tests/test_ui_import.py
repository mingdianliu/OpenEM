# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The files of a project of another program, sent to the chat page: what each of them is, what is refused, and
that the description and the report of the conversion arrive. The project is a small one written here."""
from __future__ import annotations

import base64
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from openem.migrate.files import sort_out
from openem.ui import apart, importing
from openem.ui.api import Studio
from test_migrate_aedt import SOLID, design, project
from test_migrate_mesh import MODEL, slab, text

MESH = text(*slab(), selections=[("Board of the model", 3, [1])])


def request(*files, **more):
    return {"files": [{"name": n, "text": t} for n, t in files], **more}


def test_what_each_file_is_to_the_project(tmp_path):
    project = tmp_path / "slab.java"
    project.write_text(MODEL.replace("body.mphbin", "C:\\\\parts\\\\body.step"))
    files = {n: tmp_path / n for n in ("mesh.mphtxt", "imp1.step", "body.step", "all.STP", "more.stp")}
    for f in files.values():
        f.write_text("")
    assert sort_out([project]) == (project, {})
    assert sort_out([files["mesh.mphtxt"], project]) == (project, {"geometry": str(files["mesh.mphtxt"])})
    assert sort_out([project, files["imp1.step"]])[1] == {"imp1": str(files["imp1.step"])}
    assert sort_out([project, files["body.step"]])[1] == {}                # the importer finds it by its name
    project.write_text(MODEL.replace("body.mphbin", "C:\\\\parts\\\\mesh.mphtxt"))
    assert sort_out([files["mesh.mphtxt"], project])[1] == {}
    project.write_text(MODEL)
    for name in ("body.mphbin", "other.mphbin"):
        (tmp_path / name).write_bytes(b"")
    assert sort_out([project, tmp_path / "body.mphbin"])[1] == {}
    assert sort_out([project, tmp_path / "other.mphbin"])[1] == {"geometry": str(tmp_path / "other.mphbin")}
    assert sort_out([project, files["all.STP"]])[1] == {"geometry": str(files["all.STP"])}
    with pytest.raises(ValueError, match="whole geometry: all.STP, more.stp"):
        sort_out([project, files["all.STP"], files["more.stp"]])
    with pytest.raises(ValueError, match="no project"):
        sort_out([files["all.STP"]])
    with pytest.raises(ValueError, match="more than one project"):
        sort_out([project, tmp_path / "other.java"])


def test_what_a_request_may_hold():
    files, options = importing.received(request(("C:\\work\\slab.java", "x"), ("../mesh.mphtxt", "y"), study="2",
                                                partial=1, band_ghz=[1, 2.5, 31]))
    assert files == {"slab.java": "x", "mesh.mphtxt": "y"}                  # no name leads out of the folder
    assert options == {"study": 2, "partial": True, "band": [1e9, 2.5e9, 31]}
    for bad in ({}, {"files": ["a"]}, request(("..", "x")), request(("a/", "x")), request(("a.java", None)),
                request(("a.java", "x"), ("b/a.java", "y")), request(("a.java", "x"), study=0),
                request(("a.java", "x"), study="first"), request(("a.java", "x"), band_ghz=[1]),
                request(("a.java", "x"), band_ghz=[0, 1]), request(("a.java", "x"), band_ghz=[2, 1])):
        with pytest.raises(importing.ImportFailed):
            importing.received(bad)


def test_a_binary_file_comes_in_base64(monkeypatch):
    """Byte for byte, and not at all where it is not one."""
    data, seen = bytes(range(256)) * 3, {}
    sent = {"name": "body.mphbin", "data": base64.b64encode(data).decode()}
    files, _ = importing.received({"files": [{"name": "slab.java", "text": "x\r\n"}, sent]})
    assert files == {"slab.java": "x\r\n", "body.mphbin": data}
    monkeypatch.setattr(importing.apart, "call", lambda what, seconds, folder, options: seen.update(
        {p.name: p.read_bytes() for p in Path(folder).iterdir()}))
    importing.convert(files, {})
    assert seen == {"slab.java": b"x\r\n", "body.mphbin": data}
    for bad in ({"data": "a$b="}, {"data": "abc"}, {"data": 3}, {"data": "", "text": ""}, {"data": "é"}):
        with pytest.raises(importing.ImportFailed):
            importing.received({"files": [{"name": "body.mphbin", **bad}]})


def test_a_project_becomes_the_description_and_its_report_a_message(tmp_path):
    app = Studio(tmp_path, model=lambda messages, tools: {"role": "assistant", "content": ""}, chat_wait=100)
    project = app.handle("POST", "/api/projects", {})[1]["project"]["id"]
    where = f"/api/projects/{project}/import"
    code, out = app.handle("POST", where, request(("slab.java", MODEL), ("mesh.mphtxt", MESH)))
    assert code == 200 and out["pending"] is None and out["chat_error"] is None
    assert [o["shape"] for o in out["description"]["objects"]] == ["box"] and out["preview"] and not out["error"]
    asked, said = out["chat"]
    assert asked == {"role": "user", "text": "Import mesh.mphtxt, slab.java"}
    assert said["role"] == "assistant" and "**Converted**" in said["text"] and "`material mat2`" in said["text"]

    # what cannot be taken over is an answer with its list, and the model of the page stays
    wrong = MODEL.replace('"ElectromagneticWaves"', '"HeatTransfer"')
    code, out = app.handle("POST", where, request(("slab.java", wrong), ("mesh.mphtxt", MESH)))
    assert code == 200 and len(out["chat"]) == 4 and [o["shape"] for o in out["description"]["objects"]] == ["box"]
    assert out["chat"][-1]["text"].startswith("The project was not imported")

    code, out = app.handle("POST", where, request(("half.mphtxt", MESH[:900])))
    assert code == 200 and "no project among the files" in out["chat"][-1]["text"]
    assert app.handle("POST", where, {})[0] == 400


def test_a_small_model_gets_finer_cells_by_the_speed_of_the_machine(tmp_path, monkeypatch):
    """As much work as the machine of the page does in a minute, as its last runs went."""
    app = Studio(tmp_path, model=lambda messages, tools: {"role": "assistant", "content": ""}, chat_wait=100)
    project, asked = app.handle("POST", "/api/projects", {})[1]["project"]["id"], []
    monkeypatch.setattr(importing, "convert", lambda files, options: asked.append(options["work"]) or {
        "description": None, "report": "", "error": "none"})
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    for run in ((), (4.0e9, 10.0)):                          # before its first run, and after one
        app._speed(*run)
        code, _ = app.handle("POST", f"/api/projects/{project}/import", request(("slab.java", MODEL)))
        assert code == 200
    assert asked == [60 * 1.0e8, 60 * 4.0e8]


def test_a_conversion_that_takes_too_long_is_stopped():
    with pytest.raises(importing.ImportFailed, match="longer than 0.01 s"):
        importing.convert({"slab.java": MODEL}, {"study": 1}, seconds=0.01)


def test_choices_for_an_hfss_project():
    _, options = importing.received(request(("a.aedt", "x"), design=" filter ",
                                            materials="FR408=3.7,0.012; foam=1.1\n"))
    assert options == {"study": 1, "partial": False, "design": "filter", "materials": {
        "FR408": {"permittivity": 3.7, "loss_tangent": 0.012}, "foam": {"permittivity": 1.1}}}
    _, options = importing.received(request(("a.aedt", "x"), design="", materials=""))
    assert options == {"study": 1, "partial": False}
    for bad in ({"design": 3}, {"materials": ["FR408=3.7"]}, {"materials": "FR408"}, {"materials": "=3.7"},
                {"materials": "FR408=1,2,3"}, {"materials": "FR408=high"}):
        with pytest.raises(importing.ImportFailed):
            importing.received(request(("a.aedt", "x"), **bad))


def test_hfss_files_on_the_page(tmp_path):
    pytest.importorskip("gmsh")
    from test_migrate_hfss import script                   # that file is left out without Gmsh

    app = Studio(tmp_path / "data", model=lambda messages, tools: {"role": "assistant", "content": ""},
                 chat_wait=100)
    number = app.handle("POST", "/api/projects", {})[1]["project"]["id"]

    def send(path, **more):
        files = request((path.name, path.read_text()), **more)
        code, out = app.handle("POST", f"/api/projects/{number}/import", files)
        assert code == 200 and out["pending"] is None and out["chat_error"] is None
        return out

    # a script is read: what it would do to the computer does not happen
    out = send(script(tmp_path, f'os.mkdir(r"{tmp_path / "made"}")',
                      'hfss.modeler.create_box([0, 0, 0], [20, 10, 30], name="room", material="FR408")'),
               materials="FR408=3.7,0.012")
    assert not (tmp_path / "made").exists()
    assert out["description"]["materials"]["fr408"]["permittivity"] == 3.7, out["chat"][-1]["text"]

    two = project(tmp_path, design(SOLID, name="A"), design(SOLID.replace("'body'", "'other'"), name="B"))
    assert "the designs A, B: say which one" in send(two)["chat"][-1]["text"]
    assert "`body other`" in send(two, design="B")["chat"][-1]["text"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="only Linux counts the memory of a process")
def test_a_conversion_holds_no_more_memory_than_it_may():
    code = ("from openem.ui import apart\napart._limit_memory(1 << 30)\n"
            "try:\n    bytearray(2 << 30)\nexcept MemoryError:\n    print('stopped')")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.strip() == "stopped", done.stderr


def test_a_conversion_takes_one_thread_whatever_the_server_has(monkeypatch):
    """The threads of a computer with 192 cores used up the memory it may hold, and it stood still."""
    for name in apart.ONE_THREAD:
        monkeypatch.setenv(name, "192")
    run, seen = subprocess.run, {}
    monkeypatch.setattr(apart.subprocess, "run", lambda *a, **k: (seen.update(k["env"]), run(*a, **k))[1])
    assert importing.convert({"slab.java": MODEL, "mesh.mphtxt": MESH}, {}, seconds=100)["description"]
    assert {seen[name] for name in apart.ONE_THREAD} == {"1"}


def test_the_memory_of_a_service_with_a_limit(tmp_path):
    """A conversion may take half of what its own group has, not of what the computer has."""
    (tmp_path / "system" / "page").mkdir(parents=True)
    mine = tmp_path / "mine"
    mine.write_text("0::/system/page\n")
    for name, limit in (("memory.max", "max"), ("system/memory.max", "1000000"), ("system/page/memory.max", "max")):
        (tmp_path / name).write_text(limit + "\n")
    assert apart._available(tmp_path, mine) == 1000000
    (tmp_path / "system/memory.max").unlink()
    computer = apart._available(tmp_path, mine)
    assert computer > 1 << 29 and apart._available(tmp_path, tmp_path / "none") == computer


def test_a_process_that_gives_no_answer(tmp_path):
    for function, says in (("os:abort", "ended without a result.* GiB"), ("no_such_module:f", "no_such_module")):
        with pytest.raises(apart.Stopped, match=says):
            apart.call(function, 60)


def test_a_process_finds_what_this_one_finds(tmp_path, monkeypatch):
    """A package that a notebook has added to its path, as one does with a Gmsh of one's own."""
    (tmp_path / "of_my_own.py").write_text("def double(x):\n    return {'twice': 2 * x}\n")
    monkeypatch.syspath_prepend(tmp_path)
    assert apart.call("of_my_own:double", 60, x=21) == {"twice": 42}


#: Runs ``slim`` of the page's script on one file and writes what it returns to another.
SLIM = """
import fs from "node:fs";
const [script, from, to] = process.argv.slice(2), all = fs.readFileSync(script, "utf8");
const start = all.indexOf("async function slim("), end = all.indexOf("\\n}\\n", start);
const slim = new Function(all.slice(start, end + 3) + "return slim;")();
fs.writeFileSync(to, Buffer.from(await (await slim(new Blob([fs.readFileSync(from)]))).arrayBuffer()));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node to run the script of the page")
def test_the_page_sends_only_what_is_read_of_a_model(tmp_path):
    """An archive with the members of the model as they are, whether their sizes stand before or behind them."""
    script = Path(importing.__file__).parents[2] / "site" / "assets" / "chat.js"
    (tmp_path / "slim.mjs").write_text(SLIM)
    kept = {"fileversion": b"2092:COMSOL 6.4", "dmodel.xml": b"<Model/>" * 99, "modelinfo.xml": b"<modelInfo/>",
            "geometry1.mphbin": bytes(range(256)) * 9, "geometry12.mphbin": b""}
    left = {"solution1.mphbin": bytes(3000), "mesh1.mphbin": b"m", "sub/dmodel.xml": b"x", "dmodel.xml.bak": b"y"}

    class Forward(io.BytesIO):
        """A file that cannot go back, so that the sizes come behind the data."""
        def seekable(self):
            return False

    for to in (io.BytesIO(), Forward()):
        with zipfile.ZipFile(to, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in {**left, **kept}.items():
                info = zipfile.ZipInfo(name)
                info.extra, info.comment = b"\x01\x00\x02\x00ab", b"a comment"
                info.compress_type = zipfile.ZIP_DEFLATED if len(data) > 20 else zipfile.ZIP_STORED
                with z.open(info, "w") as member:
                    member.write(data)
            z.comment = b"saved here"
        (tmp_path / "model.mph").write_bytes(to.getvalue())
        subprocess.run(["node", tmp_path / "slim.mjs", script, tmp_path / "model.mph",
                        tmp_path / "small.mph"], check=True)
        with zipfile.ZipFile(tmp_path / "small.mph") as z:
            assert z.testzip() is None and {n: z.read(n) for n in z.namelist()} == kept
    (tmp_path / "model.mph").write_bytes(b"no archive, " * 9)                    # the server says what is wrong
    subprocess.run(["node", tmp_path / "slim.mjs", script, tmp_path / "model.mph", tmp_path / "small.mph"],
                   check=True)
    assert (tmp_path / "small.mph").read_bytes() == b"no archive, " * 9


def test_a_saved_comsol_model_on_the_page(tmp_path):
    """Its bytes arrive, and it takes the same way as a Java file."""
    pytest.importorskip("gmsh")
    import test_migrate_comsol as made
    from test_migrate_mph import document, saved

    path = saved(tmp_path / "line.mph", document(*(x for part in made.line() for x in part)))
    app = Studio(tmp_path / "data", model=lambda messages, tools: {"role": "assistant", "content": ""},
                 chat_wait=100)
    number = app.handle("POST", "/api/projects", {})[1]["project"]["id"]
    sent = {"name": path.name, "data": base64.b64encode(path.read_bytes()).decode()}
    code, out = app.handle("POST", f"/api/projects/{number}/import", {"files": [sent]})
    assert code == 200 and len(out["description"]["ports"]) == 2, out["chat"][-1]["text"]
    sent["data"] = base64.b64encode(path.read_bytes()[:200]).decode()
    code, out = app.handle("POST", f"/api/projects/{number}/import", {"files": [sent]})
    assert code == 200 and "not a whole .mph file" in out["chat"][-1]["text"]
