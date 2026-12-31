# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Scene templates shared by the website's builder and ``openem serve``.

``templates.json`` holds, for each template, its parameters (default, range, type), a Python code
template with ``{name}`` placeholders, a script tail for people who copy the code, and which
monitors to send back. The website fills the placeholders in JavaScript to show the code; the local
server fills the same placeholders here and executes the result. Only numbers and booleans that pass
:func:`validate` are ever substituted, so the executed code is always one of these templates.
"""
from __future__ import annotations

import json
import math
import pathlib

TEMPLATES: dict = json.loads((pathlib.Path(__file__).with_name("templates.json")).read_text())


class TemplateError(ValueError):
    """A template name or parameter value that is not allowed."""


def validate(name: str, params: dict) -> dict:
    """Return the complete, checked parameter set for template ``name``; unknown keys, missing
    templates, non-numbers and out-of-range values raise :class:`TemplateError`."""
    if name not in TEMPLATES:
        raise TemplateError(f"unknown template {name!r}")
    spec = {p["name"]: p for p in TEMPLATES[name]["params"]}
    extra = set(params) - set(spec)
    if extra:
        raise TemplateError(f"unknown parameters {sorted(extra)}")
    out = {}
    for key, p in spec.items():
        v = params.get(key, p["default"])
        if p["type"] == "bool":
            if not isinstance(v, bool):
                raise TemplateError(f"{key} must be true or false")
            out[key] = v
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise TemplateError(f"{key} must be a finite number")
        if not p["min"] <= v <= p["max"]:
            raise TemplateError(f"{key} = {v} is outside [{p['min']}, {p['max']}]")
        out[key] = float(v)
    return out


def render(name: str, params: dict, tail: bool = False) -> str:
    """The Python source of template ``name`` with ``params`` substituted (``repr`` of each value)."""
    values = validate(name, params)
    code = TEMPLATES[name]["code"].format(**{k: repr(v) for k, v in values.items()})
    return code + (TEMPLATES[name]["tail"] if tail else "")


def build(name: str, params: dict):
    """Execute the rendered template and return its :class:`openem.em.Simulation`."""
    ns: dict = {}
    exec(compile(render(name, params), f"<openem template {name}>", "exec"), ns)  # noqa: S102
    return ns["sim"]
