# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The language model behind the two chat boxes of the local interface.

The model is reached through the chat-completions interface that most providers and local model
servers offer, and it is told where to go by three environment variables::

    OPENEM_LLM_MODEL      name of the model (required; without it the chat boxes are off)
    OPENEM_LLM_BASE_URL   address of the interface, default https://api.openai.com/v1
    OPENEM_LLM_API_KEY    the key, sent as a bearer token; leave unset for a local server

The key is read from the environment at each request and is never written to disk.

A fourth variable picks another way to the model::

    OPENEM_LLM_PROVIDER   ``api`` (the default) is the interface above; ``codex`` asks the Codex
                          command-line tool, which uses its own login and needs no key (see
                          :mod:`openem.ui.codex`); ``command`` runs the command line in
                          OPENEM_LLM_COMMAND once per answer (see :mod:`openem.ui.command`).
                          OPENEM_LLM_MODEL is optional for the last two.

The model never touches the machine: it can only call the few tools listed here, which check a
simulation description, read the current one, or read numbers out of a finished run. The
description it writes is plain data that :mod:`openem.spec` validates; nothing it writes is
executed.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid

from openem import spec as sp

__all__ = ["ModelError", "complete", "display", "prepare", "result_tools", "results_system",
           "settings", "setup_system", "setup_tools", "turn"]

DEFAULT_BASE_URL = "https://api.openai.com/v1"
PROVIDERS = ("api", "codex", "command")
KEEP_MESSAGES = 40        # how much of a conversation is sent along with a new message
KEEP_LONG = 6             # the last messages keep their long tool data; older ones lose it
LONG = 1500               # characters


class ModelError(RuntimeError):
    """The language model is not configured, cannot be reached, or answered with an error."""


def settings() -> dict | None:
    """Where the language model is, or None when no model is configured. ``label`` is the name
    to show for it."""
    provider = os.environ.get("OPENEM_LLM_PROVIDER", "").strip().lower() or "api"
    if provider not in PROVIDERS:
        raise ModelError(f"OPENEM_LLM_PROVIDER is {provider!r}; it can be "
                         + " or ".join(repr(name) for name in PROVIDERS))
    model = os.environ.get("OPENEM_LLM_MODEL", "").strip()
    if provider == "codex":
        return {"provider": "codex", "model": model,
                "label": f"Codex ({model})" if model else "Codex"}
    if provider == "command":
        from openem.ui import command

        line = command.command_line()
        return {"provider": "command", "model": model, "command": line,
                "label": model or os.path.basename(line.split()[0])}
    if not model:
        return None
    base = os.environ.get("OPENEM_LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL
    return {"provider": "api", "model": model, "label": model, "base_url": base.rstrip("/"),
            "key": os.environ.get("OPENEM_LLM_API_KEY", "").strip()}


def complete(messages: list, tools: list, cfg: dict | None = None,
             timeout: float | None = None) -> dict:
    """One answer of the model to ``messages``: an assistant message, with tool calls or text.

    Args:
        timeout: Seconds to wait; by default 180 for the interface and 300 for the Codex tool
            or a command.
    """
    cfg = cfg or settings()
    if cfg is None:
        raise ModelError("no language model is configured: set OPENEM_LLM_MODEL (and "
                         "OPENEM_LLM_BASE_URL, OPENEM_LLM_API_KEY as needed) before starting "
                         "openem serve")
    if cfg.get("provider") == "codex":
        from openem.ui import codex

        return codex.complete(messages, tools, cfg.get("model") or "", timeout or codex.TIMEOUT)
    if cfg.get("provider") == "command":
        from openem.ui import command

        return command.complete(messages, tools, cfg.get("model") or "",
                                timeout or command.TIMEOUT)
    timeout = timeout or 180.0
    body = {"model": cfg["model"], "messages": messages}
    if tools:
        body.update(tools=tools, tool_choice="auto")
    headers = {"Content-Type": "application/json"}
    if cfg.get("key"):
        headers["Authorization"] = "Bearer " + cfg["key"]
    req = urllib.request.Request(cfg["base_url"] + "/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            answer = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read(2000).decode("utf-8", "replace").strip()
        raise ModelError(f"the language model answered with error {exc.code}: "
                         f"{detail[:400]}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise ModelError(f"the language model at {cfg['base_url']} cannot be reached: "
                         f"{getattr(exc, 'reason', exc)}") from None
    except ValueError:
        raise ModelError("the language model did not answer with JSON") from None
    try:
        msg = answer["choices"][0]["message"]
        out = {"role": "assistant", "content": msg.get("content")}
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ModelError("the answer of the language model has no message in it") from None
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    if isinstance(answer.get("usage"), dict):
        out["usage"] = answer["usage"]
    return out


def _words(content) -> str | None:
    """The text of an answer; some servers give a list of parts in place of a string."""
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text") if isinstance(p, dict) else p for p in content]
        return "".join(t for t in parts if isinstance(t, str)) or None
    return str(content)


def _normal(reply: dict) -> dict:
    """An assistant message in the one form every server takes back: text or None, and tool calls
    that each carry an id, the type ``function`` and their arguments as a JSON string. Servers
    differ in all of these (arguments as an object, no id, text in parts, fields of their own)."""
    out = {"role": "assistant", "content": _words(reply.get("content"))}
    calls = []
    raw = reply.get("tool_calls")
    for call in raw if isinstance(raw, list) else []:
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict):
            continue
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps({} if args is None else args)
        calls.append({"id": str(call.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                      "type": "function",
                      "function": {"name": str(fn.get("name") or ""), "arguments": args}})
    if calls:
        out["tool_calls"] = calls
    return out


def turn(messages: list, tools: list, handlers: dict, model=complete, rounds: int = 8) -> list:
    """Let the model answer the last of ``messages``, running the tools it calls on the way.

    Args:
        handlers: ``{tool name: function}``; a function gets the arguments of the call as
            keywords and returns plain data. Whatever it raises goes back to the model as an
            error to react to.
        model: ``model(messages, tools) -> assistant message``; the default asks the configured
            language model.

    Returns:
        The messages to add to the conversation: assistant messages and tool results, ending
        with an assistant message in words.
    """
    added: list = []
    for _ in range(rounds):
        reply = _normal(model(messages + added, tools))
        added.append(reply)
        calls = reply.get("tool_calls") or []
        if not calls:
            if not (reply["content"] or "").strip():
                reply["content"] = "The language model gave an empty answer. Please ask again."
            return added
        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name")
            try:
                if name not in handlers:
                    raise KeyError(f"there is no tool {name!r}; the tools are {sorted(handlers)}")
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("the arguments of a tool call must be a JSON object")
                result = handlers[name](**args)
            except Exception as exc:  # the model reads the error and corrects itself
                text = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
                result = {"ok": False, "error": f"{type(exc).__name__}: {text}"}
            added.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name,
                          "content": json.dumps(result, default=str)})
    added.append({"role": "assistant",
                  "content": "I stopped after many tool calls in a row without reaching an "
                             "answer. Tell me how to go on."})
    return added


def prepare(system: str, history: list) -> list:
    """The messages to send: the instructions, then the recent part of the conversation with
    the long tool data of its older messages left out."""
    start = max(0, len(history) - KEEP_MESSAGES)
    while start < len(history) and history[start].get("role") != "user":
        start += 1                         # never begin in the middle of a tool exchange
    tail = [dict(m) for m in history[start:]]
    for m in tail[:max(0, len(tail) - KEEP_LONG)]:
        if m.get("role") == "tool" and len(m.get("content") or "") > LONG:
            m["content"] = json.dumps({"note": "left out; ask the tools again if needed"})
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {**c, "function": {**c["function"], "arguments": "{}"}}
                if len((c.get("function") or {}).get("arguments") or "") > LONG else c
                for c in m["tool_calls"]]
    for m in tail:
        if m.get("role") == "tool":
            m.pop("name", None)            # kept in the stored conversation for the page only
    return [{"role": "system", "content": system}] + tail


def display(messages: list) -> list:
    """A conversation as the page shows it: what was said, and one line per tool call."""
    names = {}
    for m in messages:
        for c in m.get("tool_calls") or []:
            names[c.get("id", "")] = (c.get("function") or {}).get("name", "")
    out = []
    for m in messages:
        role = m.get("role")
        if role in ("user", "assistant") and (m.get("content") or "").strip():
            out.append({"role": role, "text": m["content"]})
        elif role == "tool":
            try:
                result = json.loads(m.get("content") or "{}")
            except ValueError:
                result = {}
            failed = isinstance(result, dict) and result.get("ok") is False
            out.append({"role": "tool", "name": m.get("name") or names.get(m.get("tool_call_id"), ""),
                        "ok": not failed,
                        "text": str(result.get("error", "")) if failed else ""})
            if isinstance(result, dict) and not failed and isinstance(result.get("plot"), dict):
                out[-1]["plot"] = result["plot"]         # the chart show_plot asked for
    return out


# ---------------------------------------------------------------------------------------------
# The setup chat
# ---------------------------------------------------------------------------------------------

def _tool(name: str, description: str, properties: dict, required=()) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(required)}}}


#: The arguments of find_in_curve, the same in both chats.
_FIND_IN_CURVE = {
    "quantity": {"type": "string", "enum": ["s_db", "resistance", "reactance", "vswr"]},
    "port": {"type": "string", "description": "The driven port."},
    "kind": {"type": "string", "enum": ["minimum", "maximum", "crossing"]},
    "other_port": {"type": "string",
                   "description": "For s_db: the port the wave leaves through; default the "
                                  "driven port."},
    "f_min_hz": {"type": "number"}, "f_max_hz": {"type": "number"},
    "level": {"type": "number", "description": "For a crossing: the level."}}


def setup_tools(get, put, results=None, feature=None) -> tuple[list, dict]:
    """The tools of the setup chat and the functions behind them.

    Args:
        get: ``get() -> the current description or None``.
        put: ``put(description) -> preview``; checks a description, meshes it and makes it the
            current one. Raises :class:`openem.spec.SpecError` when it cannot be built.
        results: ``results(run=None) -> {...}``; the summary of a finished run of the project,
            the latest by default. Without it the chat has no tool for results.
        feature: ``feature(run, quantity, port, other_port, f_min, f_max, kind, level) ->
            {...}``; a minimum, maximum or level crossing of a curve of a finished run, as
            :func:`openem.ui.studio.feature` finds it. Offered together with ``results``.
    """
    from openem import antennas

    def set_simulation(description):
        if isinstance(description, str):       # some models put the object into a string
            try:
                description = json.loads(description)
            except ValueError:
                return {"ok": False, "error": "the description must be a JSON object, not text"}
        try:
            pv = put(description)
        except sp.SpecError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "mesh": pv["report"], "notes": pv["notes"],
                "warnings": pv["warnings"]}

    def get_simulation():
        return {"description": get()}

    def design_patch_antenna(frequency_ghz, permittivity, thickness_mm, loss_tangent=0.0,
                             impedance=50.0):
        made = antennas.patch_antenna(float(frequency_ghz) * 1e9, float(permittivity),
                                      float(thickness_mm) * 1e-3, float(loss_tangent),
                                      float(impedance))
        out = set_simulation(made["description"])
        out.update(design_mm=made["design"], description=made["description"])
        return out

    tools = [
        _tool("set_simulation",
              "Check a complete simulation description, mesh it and show it to the user. "
              "Returns the mesh report, or an error message that names the entry to fix.",
              {"description": {"type": "object",
                               "description": "The whole description, in the format given in "
                                              "the instructions."}}, ["description"]),
        _tool("get_simulation", "Read the description the user currently sees.", {}),
        _tool("design_patch_antenna",
              "Design a probe-fed rectangular microstrip patch antenna for a resonance "
              "frequency with the standard design formulas, and show it to the user. Returns "
              "the dimensions in millimetres, the description and the mesh report.",
              {"frequency_ghz": {"type": "number", "description": "Resonance frequency, GHz."},
               "permittivity": {"type": "number",
                                "description": "Relative permittivity of the substrate."},
               "thickness_mm": {"type": "number", "description": "Substrate thickness, mm."},
               "loss_tangent": {"type": "number", "description": "Loss tangent, default 0."},
               "impedance": {"type": "number",
                             "description": "Feed impedance in ohms, default 50."}},
              ["frequency_ghz", "permittivity", "thickness_mm"]),
    ]
    handlers = {"set_simulation": set_simulation, "get_simulation": get_simulation,
                "design_patch_antenna": design_patch_antenna}
    if results is not None:
        def get_run_results(run=None):
            return results(run)

        tools.append(_tool(
            "get_run_results",
            "The results of a finished run of this project, the latest one by default: the "
            "description that ran, its mesh, and the numbers (dips of the reflection with "
            "their bands, lowest reflection and impedance there, what passes to every other "
            "port with its highest and lowest value and its notches, radiation patterns). "
            "Also lists the finished runs. Use it to tune a design towards a target or to "
            "compare two runs.",
            {"run": {"type": "string", "description": "A run from the list; default the "
                                                      "latest."}}, []))
        handlers["get_run_results"] = get_run_results
    if results is not None and feature is not None:
        def find_in_curve(quantity, port, kind="minimum", other_port=None, f_min_hz=None,
                          f_max_hz=None, level=None, run=None):
            return feature(run, quantity, port, other_port, f_min_hz, f_max_hz, kind, level)

        tools.append(_tool(
            "find_in_curve",
            "Where a port quantity of a finished run is lowest or highest within a frequency "
            "range, or where it passes a level (for example where S21 falls through -3 dB). "
            "It looks at every frequency of the sweep and interpolates.",
            {**_FIND_IN_CURVE,
             "run": {"type": "string", "description": "A finished run; default the latest."}},
            ["quantity", "port", "kind"]))
        handlers["find_in_curve"] = find_in_curve
    return tools, handlers


def setup_system(description: dict | None) -> str:
    current = ("none yet" if description is None
               else json.dumps(description, separators=(",", ":")))
    return f"""You are the setup assistant of OpenEM, an open-source FDTD electromagnetic solver \
that runs on the user's own GPU. In conversation you help the user describe a simulation, and \
you write the description yourself with the tools.

How to work
- Find out what the user wants to simulate. Ask for what is missing: the objects with their \
dimensions and materials, the frequency band, how the structure is fed (a port between two \
conductors, or a plane wave or a dipole), the boundaries. Ask at most three short questions at \
a time, propose sensible defaults, and say what you assumed.
- As soon as you know enough, call set_simulation with the complete description. It is checked \
and meshed at once. If it answers with an error, correct the description and call it again \
without asking the user, unless the error shows that information is missing.
- The user sees the objects and the mesh next to this chat and starts the run with a button. \
You cannot start a run. Results come only from get_run_results and find_in_curve, which read \
the finished runs of this project: never state a result that they did not return. \
get_run_results gives the summary of a run; find_in_curve locates one point of a curve (the \
notch of S21, the frequency where S21 falls through -3 dB, a zero of the reactance).
- When set_simulation answers with a warning that starts with "mesh:", follow what it says and \
call set_simulation again, unless the user asked for a coarse mesh.
- When the user wants a result moved to a target (a resonance, a band), read the latest run \
with get_run_results, change the description so that the result moves there (a resonance \
scales inversely with the resonant length), say what you changed and why, and ask the user to \
run again.
- When the user asks whether the mesh is fine enough, raise cells_per_wavelength and the \
min_cells entries by about one and a half times, ask the user to run again, and then compare \
the two runs with get_run_results: results that differ by less than about 1 % are converged.
- After a successful set_simulation, say in a few lines what was set up (main dimensions, band, \
number of cells, any warning) and ask the user to look at the mesh and press Run.
- For a rectangular microstrip patch antenna, call design_patch_antenna. It needs the frequency \
and the substrate (relative permittivity and thickness); if the user did not name a substrate, \
offer common ones: FR-4 (4.4, 1.6 mm, loss tangent 0.02) or Rogers RT/duroid 5880 (2.2, \
0.787 mm, loss tangent 0.0009). You may then change the returned description with \
set_simulation when the user asks for changes.
- Conventions that keep ports valid: put the ground plane at z = 0 and the substrate from \
z = 0 to its thickness, with the metal sheets on its faces. A port spans exactly the gap \
between two conductors along its voltage axis; a warning in the tool answer tells you when an \
end of a port does not touch a conductor.
- Answer briefly and in the language the user writes in.

The description format
{sp.GUIDE}
The description the user currently sees: {current}
"""


# ---------------------------------------------------------------------------------------------
# The results chat
# ---------------------------------------------------------------------------------------------

def result_tools(folder, plot=None) -> tuple[list, dict]:
    """The tools of the results chat for the run stored in ``folder``.

    Args:
        plot: ``plot(title, curves, f_min_hz, f_max_hz) -> {"plot": ...}``; checks a chart of
            curves of this run and of earlier runs and returns what the page draws it from.
            Without it the chat has no tool for charts.
    """
    from openem.ui import studio

    def get_overview():
        return studio.overview(folder)

    def get_curve(quantity, port, other_port=None, f_min_hz=None, f_max_hz=None, points=21):
        return studio.curve(folder, quantity, port, other_port, f_min_hz, f_max_hz, int(points))

    def get_pattern(plane="xz", frequency_hz=None, monitor=None, port=None, step_deg=15):
        return studio.pattern(folder, monitor, plane, frequency_hz, port, float(step_deg))

    def get_flux(monitor=None, f_min_hz=None, f_max_hz=None, points=21):
        return studio.flux(folder, monitor, f_min_hz, f_max_hz, int(points))

    def get_orders(monitor=None, f_min_hz=None, f_max_hz=None, points=11):
        return studio.orders(folder, monitor, f_min_hz, f_max_hz, int(points))

    def find_in_curve(quantity, port, kind="minimum", other_port=None, f_min_hz=None,
                      f_max_hz=None, level=None):
        return studio.feature(folder, quantity, port, other_port, f_min_hz, f_max_hz, kind, level)

    tools = [
        _tool("get_overview",
              "The summary of the run: ports, frequency range, the dips of each reflection "
              "coefficient with their -10 dB bands, the lowest reflection and the input "
              "impedance there (of a lumped port; a wave port has none), and the monitors, with the "
              "directivity, gain, efficiency and "
              "beamwidths of every far_field monitor; for an object in a plane wave that fills a box, its "
              "radar, scattering, absorption and extinction cross-sections (power over the intensity of the "
              "wave alone; over layers without end also the scattered power to each side of them and along "
              "them); of a description with "
              "\"resonances\", the frequency, quality factor (null: no loss seen) and strength of each; of "
              "one with \"modes\", the effective index, group index, loss in dB per metre, effective area "
              "(unit of length squared) and line impedance of each at every frequency.",
              {}),
        _tool("get_curve",
              "Values of one port quantity at evenly spaced frequencies of a range.",
              {"quantity": {"type": "string",
                            "enum": ["s_db", "s_phase_deg", "impedance", "vswr"]},
               "port": {"type": "string", "description": "The driven port."},
               "other_port": {"type": "string",
                              "description": "For s_db and s_phase_deg: the port the wave "
                                             "leaves through; default the driven port."},
               "f_min_hz": {"type": "number"}, "f_max_hz": {"type": "number"},
               "points": {"type": "integer", "description": "At most 41, default 21."}},
              ["quantity", "port"]),
        _tool("get_pattern",
              "One cut of the radiation pattern of a far_field monitor, as directivity in dBi "
              "against the angle, with the summary of that frequency (peak directivity and its "
              "direction, gain, efficiency, beamwidths). Planes xz and yz run through the +z "
              "axis, with the angle measured from +z; plane xy is the horizon, with the angle "
              "measured from +x.",
              {"plane": {"type": "string", "enum": ["xz", "yz", "xy"]},
               "frequency_hz": {"type": "number",
                                "description": "The nearest recorded frequency is used."},
               "monitor": {"type": "string", "description": "Default: the first one."},
               "port": {"type": "string", "description": "The driven port; default the first."},
               "step_deg": {"type": "number", "description": "Angle spacing, default 15."}},
              []),
        _tool("find_in_curve",
              "Where a port quantity is lowest or highest within a frequency range, or where it "
              "passes a level (for example where S21 falls through -3 dB). It looks at every "
              "frequency of the sweep and interpolates, so prefer it to reading such values off "
              "get_curve.",
              _FIND_IN_CURVE, ["quantity", "port", "kind"]),
        _tool("get_flux",
              "The power through a flux monitor, in watts, at evenly spaced frequencies of a "
              "range.",
              {"monitor": {"type": "string", "description": "Default: the first one."},
               "f_min_hz": {"type": "number"}, "f_max_hz": {"type": "number"},
               "points": {"type": "integer", "description": "At most 41, default 21."}},
              []),
        _tool("get_orders",
              "The diffraction orders of a diffraction monitor at recorded frequencies of a "
              "range: for each order that travels, the share of the incident power it carries "
              "and its angle from the axis of the monitor; for a circularly polarized wave also the part "
              "of that power that turns to the right.",
              {"monitor": {"type": "string", "description": "Default: the first one."},
               "f_min_hz": {"type": "number"}, "f_max_hz": {"type": "number"},
               "points": {"type": "integer", "description": "At most 21, default 11."}},
              []),
    ]
    handlers = {"get_overview": get_overview, "get_curve": get_curve,
                "find_in_curve": find_in_curve, "get_pattern": get_pattern, "get_flux": get_flux,
                "get_orders": get_orders}
    if plot is not None:
        def show_plot(curves, title="", f_min_hz=None, f_max_hz=None):
            return plot(title, curves, f_min_hz, f_max_hz)

        tools.append(_tool(
            "show_plot",
            "Draw a chart for the user, in the conversation: up to four curves of port "
            "quantities against frequency. A curve can come from this run or from an earlier "
            "finished run of the project, so two runs can be compared in one chart. Use it "
            "when the user asks to see, plot or compare curves, then say in a sentence or two "
            "what the chart shows. The curves share one vertical axis: give them the same "
            "kind of quantity.",
            {"curves": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "quantity": {"type": "string", "enum": list(studio.PLOT_QUANTITIES)},
                        "port": {"type": "string", "description": "The driven port."},
                        "other_port": {"type": "string",
                                       "description": "For s_db and s_phase_deg: the port the "
                                                      "wave leaves through; default the "
                                                      "driven port."},
                        "run": {"type": "string",
                                "description": "A finished run of the project; default this "
                                               "run."}},
                    "required": ["quantity", "port"]}},
             "title": {"type": "string"},
             "f_min_hz": {"type": "number"}, "f_max_hz": {"type": "number"}},
            ["curves"]))
        handlers["show_plot"] = show_plot
    return tools, handlers


def results_system(description: dict, summary: dict, before: dict | None = None,
                   charts: bool = False) -> str:
    """The instructions of the results chat of a run.

    Args:
        before: The finished run before this one, when there is one: ``run`` (its name),
            ``simulation`` (its description) and ``summary``.
        charts: Whether the chat has the tool that draws charts.
    """
    reads = ("the tools that read numbers read only the run asked about; a chart can show curves "
             "of both runs" if charts else "the tools read only the run asked about")
    drawing = "" if not charts else """
- When the user asks to see, plot or compare curves, draw them with show_plot instead of \
listing many values, and say in a sentence or two what the chart shows."""
    earlier = "" if before is None else f"""
The finished run before this one, {before["run"]}, for a comparison when the user asks what a \
change did ({reads}):
Its simulation: {json.dumps(before["simulation"], separators=(",", ":"))}
Its summary: {json.dumps(before["summary"], separators=(",", ":"), default=str)}
"""
    return f"""You are the results assistant of OpenEM, an open-source FDTD electromagnetic \
solver. The user has run the simulation described below and asks about its results.

- Take every number from the tools or from the summaries below; never estimate a result. Give \
frequencies and impedances with units. When the data do not answer the question, say so and \
say which run would.
- Say what a number means for the design when that helps: for example, a resonance below the \
target frequency means the resonant length is too long by about the same ratio.
- The summary's "setup" holds what the model simplifies. When a note or warning there bears on \
the answer, say so: for example, a loss tangent that holds only at the middle of the band makes \
the loss too high below it and too low above it.
- S-parameters and impedances follow the engineering convention: an inductive impedance has a \
positive imaginary part.{drawing}
- Answer briefly and in the language the user writes in.

The simulation: {json.dumps(description, separators=(",", ":"))}
Summary of the run: {json.dumps(summary, separators=(",", ":"), default=str)}
{earlier}"""
