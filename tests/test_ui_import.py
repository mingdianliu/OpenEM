# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The files of a project of another program, sent to the chat page: what each of them is, what is refused, and
that the description and the report of the conversion arrive. The project is a small one written here."""
from __future__ import annotations

import pytest

from openem.migrate.files import sort_out
from openem.ui import importing
from openem.ui.api import Studio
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


def test_a_conversion_that_takes_too_long_is_stopped():
    with pytest.raises(importing.ImportFailed, match="longer than 0.01 s"):
        importing.convert({"slab.java": MODEL}, {"study": 1}, seconds=0.01)
