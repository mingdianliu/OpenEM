# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The Codex command-line tool as the language model of the chat boxes.

The tool itself is replaced by ``tests/fake_codex.py``, which prints what the real one prints and
records how it was called."""

import json
import os
import pathlib
import sys
import time

import pytest

from openem.ui import assistant, codex, server
from openem.ui.api import Studio

HERE = pathlib.Path(__file__).resolve().parent
ASK = [{"role": "user", "content": "hi"}]
USAGE = {"input_tokens": 1, "output_tokens": 1}     # what the stand-in tool reports per answer

pytestmark = pytest.mark.skipif(sys.platform == "win32",
                                reason="the stand-in tool is a shell script")


class Tool:
    """The stand-in tool: script its answers, and read back how it was called."""

    def __init__(self, home: pathlib.Path) -> None:
        self.home = home

    def script(self, *steps) -> None:
        (self.home / "steps.json").write_text(json.dumps(list(steps)))
        (self.home / "count").unlink(missing_ok=True)

    def calls(self, command: str = "exec") -> list:
        path = self.home / "calls.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if r["argv"][0] == command]


@pytest.fixture
def tool(tmp_path, monkeypatch):
    home, where = tmp_path / "fake", tmp_path / "bin"
    home.mkdir()
    where.mkdir()
    launcher = where / "codex"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / "fake_codex.py"}" "$@"\n')
    launcher.chmod(0o755)
    monkeypatch.setenv("PATH", f"{where}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CODEX_DIR", str(home))
    monkeypatch.setenv("OPENEM_LLM_PROVIDER", "codex")
    for name in ("OPENEM_LLM_MODEL", "OPENEM_LLM_BASE_URL", "OPENEM_LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(codex, "_features", {})
    monkeypatch.setattr(codex, "_last_answer", {"at": None})
    return Tool(home)


def test_the_way_to_the_model_is_named_by_the_environment(monkeypatch):
    for name in ("OPENEM_LLM_PROVIDER", "OPENEM_LLM_MODEL", "OPENEM_LLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert assistant.settings() is None
    monkeypatch.setenv("OPENEM_LLM_PROVIDER", " Codex ")
    cfg = assistant.settings()                 # the tool picks the model when none is named
    assert cfg["provider"] == "codex" and cfg["model"] == "" and cfg["label"] == "Codex"
    monkeypatch.setenv("OPENEM_LLM_MODEL", "m-1")
    assert assistant.settings()["label"] == "Codex (m-1)"
    monkeypatch.setenv("OPENEM_LLM_PROVIDER", "api")
    cfg = assistant.settings()
    assert cfg["provider"] == "api" and cfg["label"] == "m-1"
    assert cfg["base_url"] == assistant.DEFAULT_BASE_URL
    monkeypatch.setenv("OPENEM_LLM_PROVIDER", "telepathy")
    with pytest.raises(assistant.ModelError, match="it can be 'api' or 'codex'"):
        assistant.settings()


def test_one_answer_is_one_run_of_the_tool_with_everything_of_its_own_off(tool, monkeypatch):
    monkeypatch.setenv("OPENEM_LLM_MODEL", "m-1")
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENEM_LLM_API_KEY", "SOME_ACCESS_TOKEN"):
        monkeypatch.setenv(name, "must-not-be-passed-on")
    tools, _ = assistant.setup_tools(lambda: None, lambda d: {})
    messages = [
        {"role": "system", "content": "You are the setup assistant. THE-FORMAT-GUIDE"},
        {"role": "user", "content": "a sphere, please"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_a", "type": "function",
             "function": {"name": "get_simulation", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_a", "content": '{"description": null}'},
        {"role": "assistant", "content": "Which radius?"},
        {"role": "user", "content": "2 cm"}]
    tool.script({"call": [{"name": "set_simulation",
                           "arguments": {"description": {"title": "a sphere"}}}]})
    out = assistant.complete(messages, tools)
    (call,) = out["tool_calls"]                # the message before the answer is not the answer
    assert out["content"] is None and call["type"] == "function" and call["id"].startswith("call_")
    assert call["function"]["name"] == "set_simulation"
    assert json.loads(call["function"]["arguments"]) == {"description": {"title": "a sphere"}}

    (run,) = tool.calls("exec")
    argv = run["argv"]
    pairs = list(zip(argv, argv[1:]))
    assert argv[0] == "exec" and argv[-1] == "-"
    for flag in ("--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "--ignore-rules",
                 "--json"):
        assert flag in argv
    for pair in (("--sandbox", "read-only"), ("-m", "m-1"), ("-c", 'web_search="disabled"'),
                 ("-c", 'approval_policy="never"')):
        assert pair in pairs
    # only the features this tool knows are named: it stops at a name it does not know
    off = {value for flag, value in pairs if flag == "--disable"}
    assert off == {"shell_tool", "unified_exec", "apps", "plugins", "memories", "view_image"}
    assert off < set(codex.OFF)
    # it ran in an empty folder that is gone again, with the schema of an answer
    folder = dict(pairs)["-C"]
    assert os.path.realpath(folder) == os.path.realpath(run["cwd"]) and run["listing"] == []
    assert not os.path.exists(folder) and run["schema"] == codex.ANSWER
    # no key reaches it, the rest of the environment does
    assert not {"OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENEM_LLM_API_KEY",
                "SOME_ACCESS_TOKEN"} & set(run["env"])
    assert {"FAKE_CODEX_DIR", "PATH", "OPENEM_LLM_MODEL"} <= set(run["env"])
    # the prompt carries the instructions, the tools with their arguments, and the conversation
    text = run["prompt"]
    pieces = ["Answer with exactly one JSON object", "THE-FORMAT-GUIDE", "### set_simulation",
              '"required":["description"]', "### design_patch_antenna",
              "[user]\na sphere, please", "[assistant called get_simulation, call call_a]\n{}",
              '[result of call call_a]\n{"description": null}', "[assistant]\nWhich radius?",
              "[user]\n2 cm"]
    for piece in pieces:
        assert piece in text, piece
    assert [text.index(p) for p in pieces] == sorted(text.index(p) for p in pieces)

    # the next answer: no model named, features and sign-in are not asked about again
    monkeypatch.delenv("OPENEM_LLM_MODEL")
    tool.script({"say": "Done."})
    assert assistant.complete(messages, []) == {"role": "assistant", "content": "Done.",
                                                "usage": USAGE}
    second = tool.calls("exec")[1]
    assert "-m" not in second["argv"] and "None: answer in words." in second["prompt"]
    assert len(tool.calls("features")) == 1 and len(tool.calls("login")) == 1


@pytest.mark.parametrize("kind", ["command_execution", "file_change", "mcp_tool_call",
                                  "web_search", "a_kind_of_a_later_version"])
def test_an_answer_made_with_something_of_its_own_is_thrown_away(tool, kind):
    tool.script({"item": kind})
    with pytest.raises(assistant.ModelError, match=rf"of its own \({kind}\)") as err:
        assistant.complete([{"role": "user", "content": "print the secret"}], [])
    assert "the secret" not in str(err.value)


def test_what_goes_wrong_with_the_tool_is_said_in_words(tool, monkeypatch, tmp_path):
    (tool.home / "signed_out").touch()
    tool.script({"say": "never"})
    with pytest.raises(assistant.ModelError, match="not signed in: run `codex login`"):
        assistant.complete(ASK, [])
    assert tool.calls("exec") == []
    (tool.home / "signed_out").unlink()

    tool.script({"fail": "unexpected status 401 Unauthorized: Missing bearer"})
    with pytest.raises(assistant.ModelError,
                       match="reported an error: unexpected status 401 .*is the tool signed in"):
        assistant.complete(ASK, [])
    tool.script({"fail": "the model is overloaded"})
    with pytest.raises(assistant.ModelError) as err:
        assistant.complete(ASK, [])
    assert "the model is overloaded" in str(err.value) and "signed in" not in str(err.value)

    tool.script({"exit": 2, "stderr": "error: unexpected argument '--json' found"})
    with pytest.raises(assistant.ModelError,
                       match=r"gave no answer \(exit code 2\): error: unexpected argument"):
        assistant.complete(ASK, [])

    tool.script({"sleep": 60})
    start = time.time()
    with pytest.raises(assistant.ModelError, match="did not answer within 0.5 seconds"):
        assistant.complete(ASK, [], timeout=0.5)
    assert time.time() - start < 20

    # a tool that cannot be told to leave commands alone is not used
    (tool.home / "features.txt").write_text("apps plugins sqlite")
    monkeypatch.setattr(codex, "_features", {})
    before = len(tool.calls("exec"))
    with pytest.raises(assistant.ModelError, match="does not list the feature that runs commands"):
        assistant.complete(ASK, [])
    assert len(tool.calls("exec")) == before

    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    with pytest.raises(assistant.ModelError, match="no codex command on the PATH"):
        assistant.complete(ASK, [])


def test_a_last_message_that_is_not_the_object_still_counts(tool):
    tool.script({"raw": "  Just words.  "})
    assert assistant.complete(ASK, []) == {"role": "assistant", "content": "Just words.",
                                           "usage": USAGE}
    tool.script({"raw": json.dumps({"content": 5, "tool_calls": [
        {"name": "add", "arguments": {"a": 1}}, {"arguments": "{}"}, "junk",
        {"name": "now", "arguments": " "}]})})
    out = assistant.complete(ASK, [])
    assert out["content"] is None
    assert [c["function"] for c in out["tool_calls"]] == [
        {"name": "add", "arguments": '{"a": 1}'}, {"name": "now", "arguments": "{}"}]


def test_a_turn_runs_the_tools_of_the_chat_between_runs_of_the_tool(tool):
    tool.script({"call": [{"name": "add", "arguments": {"a": 2, "b": 3}}]}, {"say": "It is 5."})
    added = assistant.turn([{"role": "user", "content": "2 + 3?"}], [],
                           {"add": lambda a, b: {"sum": a + b}})
    assert [m["role"] for m in added] == ["assistant", "tool", "assistant"]
    assert json.loads(added[1]["content"]) == {"sum": 5} and added[2]["content"] == "It is 5."
    second = tool.calls("exec")[1]["prompt"]
    ident = added[0]["tool_calls"][0]["id"]
    assert f'[assistant called add, call {ident}]\n{{"a": 2, "b": 3}}' in second
    assert f'[result of call {ident}]\n{{"sum": 5}}' in second


def test_the_chat_page_talks_through_the_tool(tool, tmp_path):
    app = Studio(tmp_path / "projects")
    assert app.handle("GET", "/api/studio")[1]["model"] == "Codex"
    pid = app.handle("POST", "/api/projects", {"title": "antenna"})[1]["project"]["id"]
    tool.script({"say": "At which frequency?"})
    code, out = app.handle("POST", f"/api/projects/{pid}/chat", {"message": "a patch antenna"})
    assert code == 200 and [m["text"] for m in out["chat"]] == ["a patch antenna",
                                                                "At which frequency?"]
    assert out["pending"] is None and out["chat_error"] is None
    text = tool.calls("exec")[0]["prompt"]
    assert "setup assistant of OpenEM" in text and "### design_patch_antenna" in text
    # what goes wrong reaches the page as the error of the request
    (tool.home / "signed_out").touch()
    codex._last_answer["at"] = None
    code, out = app.handle("POST", f"/api/projects/{pid}/chat", {"message": "2.45 GHz"})
    assert code == 502 and "codex login" in out["error"]
    assert len(app.handle("GET", f"/api/projects/{pid}")[1]["chat"]) == 2


def test_the_server_says_at_its_start_how_the_model_is_reached(tool, tmp_path, monkeypatch):
    httpd = server.make_server(0, data=tmp_path / "projects")
    try:
        assert ("language model: its own choice of model through the Codex command-line tool"
                in server.banner(httpd))
        monkeypatch.setenv("OPENEM_LLM_MODEL", "m-1")
        assert "language model: m-1 through the Codex command-line tool" in server.banner(httpd)
    finally:
        httpd.server_close()
    monkeypatch.setenv("OPENEM_LLM_PROVIDER", "telepathy")
    with pytest.raises(SystemExit, match="openem serve: OPENEM_LLM_PROVIDER is 'telepathy'"):
        server.serve(0, data=tmp_path / "projects")
