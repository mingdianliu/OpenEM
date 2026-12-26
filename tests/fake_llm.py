# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A stand-in for a language model, for tests and for trying the chat page without a key.

It follows a fixed script instead of thinking: asked for a patch antenna with a frequency, it
calls ``design_patch_antenna``; given a JSON object, it calls ``set_simulation`` with it; asked
anything in the results chat, it calls ``get_overview`` and reports the first dip. :func:`reply`
is the script itself; run as a program, the file serves it over the chat-completions interface::

    python tests/fake_llm.py --port 8799
    OPENEM_LLM_MODEL=script OPENEM_LLM_BASE_URL=http://127.0.0.1:8799/v1 openem serve
"""

from __future__ import annotations

import argparse
import http.server
import json
import re


def _call(name: str, args: dict, n: int = 0) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": f"call_{name}_{n}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)}}]}


def _say(text: str) -> dict:
    return {"role": "assistant", "content": text}


def _number(pattern: str, text: str, default=None):
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return float(m.group(1)) if m else default


def reply(messages: list, tools: list) -> dict:
    """The scripted answer to a conversation."""
    names = {t["function"]["name"] for t in tools or []}
    last = messages[-1]
    n = len(messages)
    if last["role"] == "tool":
        result = json.loads(last["content"])
        if isinstance(result, dict) and result.get("ok") is False:
            return _say(f"That did not work: {result['error']}")
        if "mesh" in result:
            cells = result["mesh"]["total_cells_with_absorber"]
            extra = ""
            if "design_mm" in result:
                d = result["design_mm"]
                extra = f" The patch is {d['width']} mm wide and {d['length']} mm long."
            return _say(f"The simulation is set up with {cells:,} cells.{extra} "
                        "Check the mesh and press Run.")
        if "driven" in result:
            for name, entry in result["driven"].items():
                dips = entry["dips_of_the_reflection"]
                if dips:
                    return _say(f"Port {name} has its deepest dip at "
                                f"{dips[0]['frequency'] / 1e9:.3f} GHz "
                                f"({dips[0]['level_db']:.1f} dB).")
            return _say("The reflection has no dip in this band.")
        return _say("Done.")
    text = last.get("content") or ""
    if "get_overview" in names:
        return _call("get_overview", {}, n)
    start = text.find("{")
    if start >= 0 and "set_simulation" in names:
        try:
            return _call("set_simulation", {"description": json.loads(text[start:])}, n)
        except ValueError:
            return _say("That is not valid JSON.")
    freq = _number(r"([0-9.]+)\s*GHz", text)
    if "patch" in text.lower() and "design_patch_antenna" in names:
        if freq is None:
            return _say("At which frequency should the patch resonate, and on which substrate?")
        return _call("design_patch_antenna", {
            "frequency_ghz": freq,
            "permittivity": _number(r"permittivity\s*(?:of|=|:)?\s*([0-9.]+)", text, 4.4),
            "thickness_mm": _number(r"([0-9.]+)\s*mm", text, 1.6)}, n)
    return _say("Tell me what to simulate: for example a patch antenna at 2.45 GHz.")


class Handler(http.server.BaseHTTPRequestHandler):
    """``POST /v1/chat/completions`` answered by :func:`reply`. ``seen`` keeps the requests."""

    seen: list = []
    key: str | None = None            # when set, requests must carry it as a bearer token

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        type(self).seen.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                "body": body})
        if self.key is not None and self.headers.get("Authorization") != f"Bearer {self.key}":
            return self._send(401, {"error": {"message": "wrong key"}})
        if not self.path.endswith("/chat/completions"):
            return self._send(404, {"error": {"message": "not found"}})
        answer = reply(body["messages"], body.get("tools") or [])
        self._send(200, {"model": body.get("model"), "choices": [
            {"index": 0, "message": answer, "finish_reason": "stop"}]})

    def _send(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8799)
    port = ap.parse_args().port
    print(f"scripted model on http://127.0.0.1:{port}/v1")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
