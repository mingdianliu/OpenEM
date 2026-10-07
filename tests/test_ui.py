# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The scene templates and the request checks of ``openem serve``; CPU only."""
import numpy as np
import pytest

from openem.ui import templates as tpl
from openem.ui.server import allowed


@pytest.mark.parametrize("name", sorted(tpl.TEMPLATES))
def test_template_defaults_build(name):
    sim = tpl.build(name, {})
    assert 1e4 < int(np.prod(sim.grid.num_cells)) < 5e7
    mons = {m.name for m in sim.monitors}
    spec = tpl.TEMPLATES[name]["outputs"]
    assert {s["monitor"] for s in spec["spectra"]} <= mons and spec["field"]["monitor"] in mons


@pytest.mark.parametrize("name", sorted(tpl.TEMPLATES))
def test_template_limits_build(name):
    """Every parameter at its lower and at its upper bound still gives a valid Simulation."""
    for p in tpl.TEMPLATES[name]["params"]:
        if p["type"] == "bool":
            continue
        for v in (p["min"], p["max"]):
            if p["name"] == "dl":
                continue                       # the cell count, not the template, limits dl
            tpl.build(name, {p["name"]: v})


@pytest.mark.parametrize("params", [{"n": 99.0}, {"n": "2"}, {"n": float("nan")}, {"n": True},
                                    {"subpixel": 1}, {"unknown": 1.0}])
def test_bad_parameters_rejected(params):
    with pytest.raises(tpl.TemplateError):
        tpl.validate("slab", params)


def test_unknown_template_rejected():
    with pytest.raises(tpl.TemplateError):
        tpl.validate("os", {})


def test_rendered_code_only_substitutes_numbers():
    code = tpl.render("slab", {"n": 1.5, "subpixel": False})
    assert "wavelength, n_slab, thickness, dl = 1.0, 1.5, 0.3, 0.02" in code
    assert "subpixel=False" in code and "{" not in code.replace("dict(", "")


def test_request_checks():
    ok = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765", "Content-Type": "application/json"}
    assert allowed(ok, 8765, post=True)
    assert allowed({"Host": "localhost:8765"}, 8765, post=False)
    assert not allowed({**ok, "Host": "evil.example:8765"}, 8765, post=False)          # DNS rebinding
    assert not allowed({**ok, "Origin": "https://evil.example"}, 8765, post=True)       # cross-site POST
    assert not allowed({**ok, "Content-Type": "text/plain"}, 8765, post=True)          # simple-request POST
    assert not allowed({**ok, "Host": "127.0.0.1:9999"}, 8765, post=False)
