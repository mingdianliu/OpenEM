# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Any command-line program as the language model of the chat boxes (``openem.ui.command``).

The program is a small Python script written by each test: it reads the prompt and prints what a
real one would print."""

import json
import sys

import pytest

from openem.ui import assistant, command

ASK = [{"role": "user", "content": "hi"}]
TOOL = [{"type": "function", "function": {"name": "get_simulation", "description": "Read it.",
                                          "parameters": {"type": "object", "properties": {}}}}]


@pytest.fixture
def program(tmp_path, monkeypatch):
    """Set the command to a script with the given body; the body sees ``prompt`` and ``argv``."""
    monkeypatch.setenv("OPENEM_LLM_PROVIDER", "command")
    monkeypatch.delenv("OPENEM_LLM_MODEL", raising=False)

    def make(body: str, extra: str = "") -> None:
        script = tmp_path / "model.py"
        script.write_text("import json, os, sys\nprompt = sys.stdin.read()\nargv = sys.argv[1:]\n"
                          + body + "\n")
        monkeypatch.setenv("OPENEM_LLM_COMMAND", f'"{sys.executable}" "{script}" {extra}')

    return make


def test_the_command_is_named_by_the_environment(monkeypatch):
    monkeypatch.setenv("OPENEM_LLM_PROVIDER", "command")
    monkeypatch.delenv("OPENEM_LLM_COMMAND", raising=False)
    monkeypatch.delenv("OPENEM_LLM_MODEL", raising=False)
    with pytest.raises(assistant.ModelError, match="OPENEM_LLM_COMMAND is empty"):
        assistant.settings()
    monkeypatch.setenv("OPENEM_LLM_COMMAND", "/opt/tools/answer --fast")
    cfg = assistant.settings()
    assert cfg["provider"] == "command" and cfg["label"] == "answer"
    monkeypatch.setenv("OPENEM_LLM_MODEL", "m-2")
    assert assistant.settings()["label"] == "m-2"


def test_the_program_gets_the_prompt_and_its_object_is_the_answer(program, monkeypatch, tmp_path):
    seen = tmp_path / "seen.json"
    program(f"""json.dump({{"prompt": prompt, "argv": argv, "cwd": os.listdir("."),
           "file": open(argv[5]).read()}}, open({str(seen)!r}, "w"))
print(json.dumps({{"content": None,
                  "tool_calls": [{{"name": "get_simulation", "arguments": "{{}}"}}]}}))""",
            extra="--model {model} --schema {schema} --file {schema_file}")
    monkeypatch.setenv("OPENEM_LLM_MODEL", "m-2")
    reply = assistant.complete([{"role": "system", "content": "Be brief."}] + ASK, TOOL)
    assert reply["content"] is None
    call = reply["tool_calls"][0]
    assert call["function"] == {"name": "get_simulation", "arguments": "{}"}
    got = json.loads(seen.read_text())
    assert "Be brief." in got["prompt"] and "### get_simulation" in got["prompt"]
    assert got["prompt"].rstrip().endswith("as the JSON object.")
    assert got["cwd"] == []                                 # an empty folder of its own
    assert got["argv"][:2] == ["--model", "m-2"]
    assert json.loads(got["argv"][3])["required"] == ["content", "tool_calls"]   # one argument
    assert json.loads(got["file"]) == json.loads(got["argv"][3])    # the file holds the same


def test_a_wrapper_around_the_answer_is_opened(program):
    program("""print(json.dumps({"type": "result", "is_error": False, "result": "ignored",
    "structured_output": {"content": "Hello.", "tool_calls": []},
    "usage": {"input_tokens": 7, "output_tokens": 3, "note": "x"}, "total_cost_usd": 0.01}))""")
    assert assistant.complete(ASK, []) == {
        "role": "assistant", "content": "Hello.",
        "usage": {"input_tokens": 7, "output_tokens": 3, "cost_usd": 0.01}}
    program("""print(json.dumps({"result": json.dumps({"content": "From text.",
                                                     "tool_calls": []})}))""")
    assert assistant.complete(ASK, []) == {"role": "assistant", "content": "From text."}
    program('print("Just words.")')
    assert assistant.complete(ASK, []) == {"role": "assistant", "content": "Just words."}


def test_what_goes_wrong_with_the_command_is_said_in_words(program, monkeypatch):
    program('sys.stderr.write("not signed in\\n"); sys.exit(3)')
    with pytest.raises(assistant.ModelError, match="exit code 3: not signed in"):
        assistant.complete(ASK, [])
    program('print(json.dumps({"result": "quota used up", "is_error": True}))')
    with pytest.raises(assistant.ModelError, match="reported an error: quota used up"):
        assistant.complete(ASK, [])
    program("pass")
    with pytest.raises(assistant.ModelError, match="printed no answer"):
        assistant.complete(ASK, [])
    program("import time; time.sleep(30)")
    with pytest.raises(assistant.ModelError, match="did not answer within 1 seconds"):
        command.complete(ASK, [], timeout=1)
    monkeypatch.setenv("OPENEM_LLM_COMMAND", "/nonexistent/openem-model-tool")
    with pytest.raises(assistant.ModelError, match="the command could not be started"):
        assistant.complete(ASK, [])


def test_a_turn_runs_the_tools_of_the_chat_between_runs_of_the_command(program, tmp_path):
    count = tmp_path / "count"
    program(f"""n = int(open({str(count)!r}).read()) if os.path.exists({str(count)!r}) else 0
open({str(count)!r}, "w").write(str(n + 1))
if n == 0:
    print(json.dumps({{"content": None,
                      "tool_calls": [{{"name": "get_simulation", "arguments": "{{}}"}}]}}))
else:
    assert "[result of call" in prompt and "none yet" in prompt
    print(json.dumps({{"content": "Nothing is set up yet.", "tool_calls": []}}))""")
    added = assistant.turn(ASK, TOOL, {"get_simulation": lambda: {"description": "none yet"}})
    assert [m["role"] for m in added] == ["assistant", "tool", "assistant"]
    assert added[-1]["content"] == "Nothing is set up yet." and "usage" not in added[-1]
