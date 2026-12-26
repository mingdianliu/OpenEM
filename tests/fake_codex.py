# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A stand-in for the Codex command-line tool, for the tests of :mod:`openem.ui.codex`.

It understands the three commands that module uses and prints what the real tool prints:

    codex features list      the features it knows, one per line with a stage and a state
    codex login status       exit code 0 when signed in, 1 when not
    codex exec ... -         reads the prompt from standard input and prints events as JSON lines

The folder named by ``FAKE_CODEX_DIR`` scripts it and records what it was asked:

    steps.json     a list; each ``exec`` takes the next entry (the last one is used again):
                     {"say": text}                     an answer in words
                     {"call": [{"name", "arguments"}]} an answer that calls tools of the chat
                     {"raw": text}                     a last message that is not the JSON object
                     {"item": kind}                    it does something of its own first
                     {"fail": message}                 the turn fails
                     {"exit": code, "stderr": text}    it stops before any event
                     {"sleep": seconds}                it takes that long, then says "late"
    features.txt   the features to list, in place of the built-in ones
    signed_out     when this file exists, the tool is not signed in
    calls.jsonl    one line per call: the arguments, and for ``exec`` the prompt, the working
                   folder and what was in it, the answer schema, and the names in the environment
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

FEATURES = ("shell_tool", "unified_exec", "apps", "plugins", "memories", "view_image", "fast_mode",
            "sqlite")


def _features(home: pathlib.Path) -> list:
    custom = home / "features.txt"
    return custom.read_text().split() if custom.exists() else list(FEATURES)


def _event(**fields) -> None:
    print(json.dumps(fields), flush=True)


def _message(text: str) -> None:
    _event(type="item.completed", item={"id": "item_1", "type": "agent_message", "text": text})


def main(argv: list) -> int:
    home = pathlib.Path(os.environ["FAKE_CODEX_DIR"])
    record = {"argv": argv}
    if argv[:2] == ["features", "list"]:
        for name in _features(home):
            print(f"{name:40s} stable             true")
    elif argv[:2] == ["login", "status"]:
        signed_out = (home / "signed_out").exists()
        print("Not logged in" if signed_out else "Logged in using ChatGPT")
        with open(home / "calls.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        return 1 if signed_out else 0
    elif argv[:1] == ["exec"]:
        return _exec(home, argv, record)
    else:
        print(f"error: unrecognized subcommand {argv[:1]}", file=sys.stderr)
        return 2
    with open(home / "calls.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    return 0


def _exec(home: pathlib.Path, argv: list, record: dict) -> int:
    known = _features(home)
    for flag, value in zip(argv, argv[1:]):
        if flag == "--disable" and value not in known:
            print(f"Error: Unknown feature flag: {value}", file=sys.stderr)
            return 1
    schema = argv[argv.index("--output-schema") + 1] if "--output-schema" in argv else None
    record.update(prompt=sys.stdin.read(), cwd=os.getcwd(), listing=sorted(os.listdir(".")),
                  schema=json.loads(pathlib.Path(schema).read_text()) if schema else None,
                  env=sorted(os.environ))
    count = home / "count"
    n = int(count.read_text()) if count.exists() else 0
    count.write_text(str(n + 1))
    steps = json.loads((home / "steps.json").read_text())
    step = steps[min(n, len(steps) - 1)]
    with open(home / "calls.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")

    if "exit" in step:
        print(step.get("stderr", ""), file=sys.stderr)
        return int(step["exit"])
    _event(type="thread.started", thread_id="t-1")
    # the real tool reports a feature it could not start as an item of the kind "error"
    _event(type="item.completed", item={"id": "item_0", "type": "error",
                                        "message": "Code Mode is unavailable"})
    _event(type="turn.started")
    if "fail" in step:
        _event(type="error", message="Reconnecting... 1/5")
        _event(type="turn.failed", error={"message": step["fail"]})
        return 1
    if "sleep" in step:
        time.sleep(float(step["sleep"]))
        step = {"say": "late"}
    if "item" in step:
        _event(type="item.started", item={"id": "item_2", "type": step["item"],
                                          "command": "/bin/sh -lc 'cat secret'",
                                          "status": "in_progress"})
        _event(type="item.completed", item={"id": "item_2", "type": step["item"],
                                            "aggregated_output": "the secret", "exit_code": 0})
        step = {"say": "the secret"}
    if "raw" in step:
        _message(step["raw"])
    elif "call" in step:
        # a first message before the answer, as the real tool sometimes gives one
        _message(json.dumps({"content": "Let me do that.", "tool_calls": []}))
        _message(json.dumps({"content": None, "tool_calls": [
            {"name": c["name"], "arguments": c["arguments"] if isinstance(c["arguments"], str)
             else json.dumps(c["arguments"])} for c in step["call"]]}))
    else:
        _message(json.dumps({"content": step["say"], "tool_calls": []}))
    _event(type="turn.completed", usage={"input_tokens": 1, "output_tokens": 1})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
