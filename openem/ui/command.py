# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Any command-line program as the language model of the chat boxes.

With ``OPENEM_LLM_PROVIDER=command`` each answer of the model is one run of the command line in
``OPENEM_LLM_COMMAND``. The program gets one text on its standard input, the same text the Codex
route sends (:func:`openem.ui.codex.prompt`): the rules of the exchange, the instructions and the
tools of the chat, and the conversation. It has to print the next message of the assistant as one
JSON object, ``{"content": ..., "tool_calls": [...]}``.

Three placeholders in the command line are filled in for each run::

    {model}         the value of OPENEM_LLM_MODEL (empty when unset)
    {schema}        the JSON Schema of the answer, as one argument
    {schema_file}   the path of a file that holds the same schema

The output may be the object itself or a wrapper around it: when the program prints a JSON object
with a ``structured_output`` member (an object) or a ``result`` member (a text), the answer is
taken from there, and ``usage`` and ``total_cost_usd`` members of the wrapper are kept as the
usage of the answer. Text that is not such an object counts as words for the user.

The program runs in an empty temporary folder and is stopped after :data:`TIMEOUT` seconds. What
it may do besides answering is decided by its own command line: give a coding agent the options
that take its tools away, as :mod:`openem.ui.codex` does for the Codex tool.
"""

from __future__ import annotations

import json
import os
import pathlib
import shlex
import tempfile

from openem.ui import codex
from openem.ui.assistant import ModelError

__all__ = ["TIMEOUT", "command_line", "complete"]

TIMEOUT = 300.0               # seconds one answer may take


def command_line() -> str:
    """The command line of ``OPENEM_LLM_COMMAND``; it is an error to have none."""
    line = os.environ.get("OPENEM_LLM_COMMAND", "").strip()
    if not line:
        raise ModelError("OPENEM_LLM_PROVIDER is command, but OPENEM_LLM_COMMAND is empty: set it "
                         "to the command line that reads a prompt and prints the answer")
    return line


def _unwrap(text: str) -> tuple[str, dict]:
    """The answer text inside what the program printed, and the usage its wrapper reports."""
    try:
        obj = json.loads(text)
    except ValueError:
        return text, {}
    if not isinstance(obj, dict):
        return text, {}
    usage = {}
    if isinstance(obj.get("usage"), dict):
        usage.update({k: v for k, v in obj["usage"].items() if isinstance(v, (int, float))})
    if isinstance(obj.get("total_cost_usd"), (int, float)):
        usage["cost_usd"] = obj["total_cost_usd"]
    if isinstance(obj.get("structured_output"), dict):
        return json.dumps(obj["structured_output"]), usage
    if isinstance(obj.get("result"), str) and not {"content", "tool_calls"} & set(obj):
        if obj.get("is_error"):
            raise ModelError(f"the command reported an error: {obj['result'][:400]}")
        return obj["result"], usage
    return text, usage


def complete(messages: list, tools: list, model: str = "", timeout: float = TIMEOUT) -> dict:
    """One answer of the model to ``messages``, asked through the configured command.

    Returns:
        An assistant message as :func:`openem.ui.assistant.complete` gives it, with a ``usage``
        member when the program reported one.
    """
    template = shlex.split(command_line())
    if not template:
        raise ModelError("OPENEM_LLM_COMMAND holds no command")
    schema = json.dumps(codex.ANSWER, separators=(",", ":"))
    with tempfile.TemporaryDirectory(prefix="openem-llm-") as tmp:
        work = pathlib.Path(tmp, "empty")
        work.mkdir()
        schema_file = pathlib.Path(tmp, "answer.json")
        schema_file.write_text(schema)
        args = [part.replace("{model}", model).replace("{schema_file}", str(schema_file))
                .replace("{schema}", schema) for part in template]
        try:
            run = codex._ask(args, dict(os.environ), timeout, codex.prompt(messages, tools),
                             str(work))
        except ModelError as exc:
            raise ModelError(str(exc).replace("the codex command", "the command")
                             .replace("the Codex tool", "the command")) from None
    if run.returncode != 0:
        detail = next((ln.strip() for ln in (run.stderr + "\n" + run.stdout).splitlines()
                       if ln.strip()), "")
        raise ModelError(f"the command ended with exit code {run.returncode}"
                         + (f": {detail[:400]}" if detail else ""))
    text, usage = _unwrap(run.stdout.strip())
    if not text.strip():
        raise ModelError("the command printed no answer")
    answer = codex._answer(text)
    if usage:
        answer["usage"] = usage
    return answer
