# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The Codex command-line tool as the language model of the chat boxes.

With ``OPENEM_LLM_PROVIDER=codex`` the chat boxes need no interface and no key: each answer of
the model is one run of ``codex exec``, which uses the login of that tool (for example a ChatGPT
subscription). The tool must be installed and signed in (``codex login``) for the user that runs
``openem serve``.

Codex is a coding agent: left to itself it runs commands, reads files and uses the apps of the
account it is signed in to. Here it may only write one answer. Each run

- gets the instructions, the tools of the chat and the conversation as one prompt, and has to
  answer with one JSON object (``--output-schema``) that either calls tools of the chat or holds
  the text for the user;
- starts in an empty temporary folder, without the Codex configuration of the user, in the
  read-only sandbox, with web search off and with every feature switched off that would give it
  a tool of its own (:data:`OFF`);
- is read back as a stream of events (``--json``). If an event shows that the tool has used
  something of its own after all, the answer is thrown away.

Keys in the environment are not passed on, so the login of the tool is the only way it reaches a
model. The tool keeps nothing between runs (``--ephemeral``): the conversation lives in the
project folder, as with any other model.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid

from openem.ui.assistant import ModelError

__all__ = ["OFF", "TIMEOUT", "complete", "prompt"]

#: Features that are switched off in every run, as far as the installed tool knows them: commands
#: and code, apps and plugins of the account, memories, further agents, images, browsers, hooks.
OFF = ("shell_tool", "unified_exec", "code_mode_host", "apps", "plugins", "remote_plugin",
       "plugin_sharing", "memories", "multi_agent", "view_image", "image_generation",
       "browser_use", "browser_use_external", "browser_use_full_cdp_access", "in_app_browser",
       "computer_use", "skill_search", "skill_mcp_dependency_install", "tool_suggest",
       "tool_call_mcp_elicitation", "hooks", "goals", "sleep_tool", "shell_snapshot",
       "personality")

#: The feature behind command execution. A tool that does not list it cannot be told to leave
#: commands alone, so it is not used at all.
NEEDED = "shell_tool"

#: What an answer looks like. The arguments of a call are a JSON object written into a string, as
#: in the chat-completions interface: a schema for strict output cannot leave an object open.
ANSWER = {
    "type": "object",
    "properties": {
        "content": {"type": ["string", "null"]},
        "tool_calls": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "arguments": {"type": "string"}},
            "required": ["name", "arguments"], "additionalProperties": False}}},
    "required": ["content", "tool_calls"], "additionalProperties": False}

#: Kinds of items a run may produce. Anything else (a command, a file change, a call of an app,
#: a web search, another agent) means the tool acted on its own.
ALLOWED_ITEMS = frozenset({"agent_message", "reasoning", "error"})

TIMEOUT = 300.0               # seconds one answer may take
SIGNED_IN_FOR = 600.0         # seconds an answer counts as proof that the tool is still signed in

RULES = """\
You are the language model behind a chat box of another program. That program gives you its \
instructions, its tools and the conversation below, and shows your answer to its user.

Rules of this exchange
- Use nothing of your own environment: no commands, no files, no web search, no other agents, no \
plans. None of it is available here, and an answer made with it is thrown away.
- Answer with exactly one JSON object: {"content": ..., "tool_calls": [...]}.
- To call tools of the program, list them in "tool_calls" and set "content" to null. Each entry \
has the "name" of the tool and its "arguments": one JSON object written into a string, "{}" when \
the tool takes none. The program runs the calls in order and gives you their results in the \
next exchange.
- To answer the user, put the text in "content" and leave "tool_calls" empty.
- Where the instructions below speak of calling a tool, they mean a tool of the program, called \
in this way."""

_one_at_a_time = threading.Lock()      # a run is a process of its own; keep the machine free
_features: dict = {}                   # path of the tool -> names of the features it knows
_last_answer: dict = {"at": None}      # time.monotonic() of the last answer


def prompt(messages: list, tools: list) -> str:
    """One text with everything a chat-completions request would carry."""
    system = "\n\n".join((m.get("content") or "").strip() for m in messages
                         if m.get("role") == "system")
    parts = [RULES, "## Instructions of the program\n" + (system or "None.")]
    if tools:
        lines = ["## Tools of the program"]
        for tool in tools:
            fn = tool.get("function") or {}
            lines.append(f"### {fn.get('name')}\n{fn.get('description') or ''}\n"
                         "Arguments (JSON Schema): "
                         + json.dumps(fn.get("parameters") or {}, separators=(",", ":")))
        parts.append("\n".join(lines))
    else:
        parts.append("## Tools of the program\nNone: answer in words.")
    talk = ["## Conversation"]
    for m in messages:
        role = m.get("role")
        if role == "user":
            talk.append("[user]\n" + str(m.get("content") or ""))
        elif role == "assistant":
            if (m.get("content") or "").strip():
                talk.append("[assistant]\n" + m["content"])
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                talk.append(f"[assistant called {fn.get('name')}, call {call.get('id')}]\n"
                            f"{fn.get('arguments') or '{}'}")
        elif role == "tool":
            talk.append(f"[result of call {m.get('tool_call_id')}]\n{m.get('content') or ''}")
    parts.append("\n\n".join(talk))
    parts.append("Give the next message of the assistant now, as the JSON object.")
    return "\n\n".join(parts) + "\n"


def _environment() -> dict:
    """The environment of a run: everything but keys, so that only the login of the tool counts."""
    return {k: v for k, v in os.environ.items()
            if not (k.endswith(("_API_KEY", "_ACCESS_TOKEN")) or k.startswith("OPENAI_"))}


def _ask(args: list, env: dict, timeout: float, text: str | None = None, cwd: str | None = None):
    """Run the tool and wait for it. One that takes too long is stopped with everything it started
    (the command is a launcher that starts the real program)."""
    try:
        proc = subprocess.Popen(
            args, stdin=subprocess.DEVNULL if text is None else subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
            errors="replace", env=env, cwd=cwd, start_new_session=True)
    except OSError as exc:
        raise ModelError(f"the codex command could not be started: {exc}") from None
    try:
        out, err = proc.communicate(text, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (AttributeError, OSError):          # no process groups here, or already gone
            proc.kill()
        proc.communicate()
        raise ModelError(f"the Codex tool did not answer within {timeout:g} seconds; it was "
                         "stopped") from None
    return subprocess.CompletedProcess(args, proc.returncode, out, err)


def _known(exe: str, env: dict) -> set:
    """Names of the features the installed tool knows; it stops at a name it does not know."""
    if exe not in _features:
        out = _ask([exe, "features", "list"], env, 30)
        names = {line.split()[0] for line in out.stdout.splitlines() if line.split()}
        if out.returncode != 0 or NEEDED not in names:
            raise ModelError("this codex command does not list the feature that runs commands "
                             f"({NEEDED!r} in `codex features list`), so it cannot be told to "
                             "leave this machine alone; it is not used")
        _features[exe] = names
    return _features[exe]


def _signed_in(exe: str, env: dict) -> None:
    at = _last_answer["at"]
    if at is not None and time.monotonic() - at < SIGNED_IN_FOR:
        return
    if _ask([exe, "login", "status"], env, 30).returncode != 0:
        raise ModelError("the Codex command-line tool is not signed in: run `codex login` as the "
                         "user that runs openem serve (with the same CODEX_HOME, if that is set)")


def _answer(text: str) -> dict:
    """The assistant message that a final text of the tool holds."""
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
    if not isinstance(obj, dict) or not {"content", "tool_calls"} & set(obj):
        return {"role": "assistant", "content": text.strip()}          # words after all
    content = obj.get("content")
    out = {"role": "assistant", "content": content if isinstance(content, str) else None}
    calls = []
    raw = obj.get("tool_calls")
    for call in raw if isinstance(raw, list) else []:
        if not isinstance(call, dict) or not call.get("name"):
            continue
        args = call.get("arguments")
        if not isinstance(args, str):
            args = json.dumps({} if args is None else args)
        calls.append({"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                      "function": {"name": str(call["name"]), "arguments": args.strip() or "{}"}})
    if calls:
        out["tool_calls"] = calls
    return out


def _read(run) -> dict:
    """The answer in the events of a run, or the reason there is none."""
    last = failure = used = note = usage = None
    for line in run.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type")
        item = event.get("item")
        if isinstance(item, dict):
            if item.get("type") not in ALLOWED_ITEMS:
                used = used or str(item.get("type"))
            elif item.get("type") == "agent_message" and kind == "item.completed":
                last = item.get("text")
        elif kind == "turn.completed" and isinstance(event.get("usage"), dict):
            usage = {k: v for k, v in event["usage"].items() if isinstance(v, (int, float))}
        elif kind == "turn.failed":
            error = event.get("error")
            failure = str((error.get("message") if isinstance(error, dict) else error)
                          or "no reason given")
        elif kind == "error":
            note = str(event.get("message") or "")
    if used:
        raise ModelError(f"the Codex tool did something of its own ({used}) in place of only "
                         "answering; its answer was thrown away. Please send the message again")
    if failure:
        hint = (" (is the tool signed in? `codex login status` tells)"
                if "401" in failure or "nauthorized" in failure else "")
        raise ModelError(f"the Codex tool reported an error: {failure[:400]}{hint}")
    if not isinstance(last, str) or not last.strip():
        detail = note or next((ln.strip() for ln in run.stderr.splitlines() if ln.strip()), "")
        raise ModelError(f"the Codex tool gave no answer (exit code {run.returncode})"
                         + (f": {detail[:400]}" if detail else ""))
    _last_answer["at"] = time.monotonic()
    answer = _answer(last)
    if usage:
        answer["usage"] = usage
    return answer


def complete(messages: list, tools: list, model: str = "", timeout: float = TIMEOUT) -> dict:
    """One answer of the model to ``messages``, asked through ``codex exec``.

    Args:
        model: Name of the model for the tool; empty for the one it picks itself.

    Returns:
        An assistant message as :func:`openem.ui.assistant.complete` gives it.
    """
    exe = shutil.which("codex")
    if exe is None:
        raise ModelError("OPENEM_LLM_PROVIDER is codex, but there is no codex command on the PATH "
                         "of openem serve: install the Codex command-line tool and sign in with "
                         "`codex login`")
    env = _environment()
    known = _known(exe, env)
    with _one_at_a_time:
        _signed_in(exe, env)
        with tempfile.TemporaryDirectory(prefix="openem-codex-") as tmp:
            work = pathlib.Path(tmp, "empty")
            work.mkdir()
            schema = pathlib.Path(tmp, "answer.json")
            schema.write_text(json.dumps(ANSWER))
            args = [exe, "exec", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
                    "--ignore-rules", "--sandbox", "read-only", "--color", "never", "--json",
                    "-c", 'web_search="disabled"', "-c", 'approval_policy="never"',
                    "--output-schema", str(schema), "-C", str(work)]
            for name in OFF:
                if name in known:
                    args += ["--disable", name]
            if model:
                args += ["-m", model]
            run = _ask(args + ["-"], env, timeout, prompt(messages, tools), str(work))
    return _read(run)
