# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The calls in a Java file that builds a model, read as text.

A program that saves a model "for Java" writes one class whose methods are long lists of chained calls,

    model.component("comp1").geom("geom1").feature("blk1").set("size", new String[]{"w", "h", "1"});

and a ``main`` that says in which order those methods run. :func:`calls` gives these chains in that order, as
``(line, [(method, arguments), ...])`` with plain Python values. Nothing is compiled or run, and a statement
of any other form is an error.
"""

from __future__ import annotations

import re


class JavaError(ValueError):
    """A statement that is not one of the chained calls this module reads."""


_WORD = re.compile(r"""
    (?P<space>\s+|//[^\n]*|/\*.*?\*/)
  | (?P<text>"(?:[^"\\\n]|\\.)*")
  | (?P<number>-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?[dDfFlL]?)
  | (?P<name>[A-Za-z_]\w*)
  | (?P<sign>[-+.,;(){}\[\]=<>@&|!*/:?'])
""", re.VERBOSE | re.DOTALL)
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "0": "\0"}


def _words(source: str) -> list:
    out, at, line = [], 0, 1
    while at < len(source):
        m = _WORD.match(source, at)
        if not m:
            raise JavaError(f"line {line}: cannot read {source[at:at + 30]!r}")
        if m.lastgroup != "space":
            out.append((m.lastgroup, m.group(), line))
        line += m.group().count("\n")
        at = m.end()
    return out


def _text(word: str) -> str:
    return re.sub(r"\\(u+[0-9a-fA-F]{4}|.)",
                  lambda m: chr(int(m.group(1)[-4:], 16)) if m.group(1)[0] == "u" else
                  _ESCAPES.get(m.group(1), m.group(1)), word[1:-1])


class _Reader:
    def __init__(self, source):
        self.words, self.at = _words(source), 0

    def peek(self, ahead=0) -> str:
        return self.words[self.at + ahead][1] if self.at + ahead < len(self.words) else ""

    @property
    def line(self) -> int:
        return self.words[min(self.at, len(self.words) - 1)][2]

    def take(self, want=None) -> str:
        word = self.peek()
        if want is not None and word != want:
            raise JavaError(f"line {self.line}: {want!r} is missing before {word!r}")
        self.at += 1
        return word

    def skip_block(self) -> None:
        """Past the bracketed block that begins here."""
        deep = 0
        while True:
            word = self.take()
            if not word:
                raise JavaError("the file ends inside a block")
            deep += (word == "{") - (word == "}")
            if deep == 0:
                return

    def value(self):
        kind, word, line = self.words[self.at]
        if kind == "text":
            out = _text(self.take())
            while self.peek() == "+":                        # a long text in several pieces
                self.take()
                more = self.value()
                out += more if isinstance(more, str) else str(more)
            return out
        if kind == "number":
            self.take()
            word = word.rstrip("dDfFlL")
            return float(word) if re.search(r"[.eE]", word) else int(word)
        if word in ("true", "false", "null"):
            self.take()
            return {"true": True, "false": False}.get(word)
        if word in ("Double", "Float") and self.peek(1) == ".":
            self.at += 3
            limits = {
                "POSITIVE_INFINITY": float("inf"),
                "NEGATIVE_INFINITY": float("-inf"),
                "NaN": float("nan"),
            }
            if self.peek(-1) in limits:
                return limits[self.peek(-1)]
        if word == "new":
            self.take()
            self.take()
            while self.peek() == "[":
                self.take("[")
                self.take("]")
            return self.row()
        if word == "{":
            return self.row()
        raise JavaError(f"line {line}: a value cannot begin with {word!r}")

    def row(self) -> list:
        self.take("{")
        out = []
        while self.peek() != "}":
            out.append(self.value())
            if self.peek() == ",":
                self.take()
        self.take("}")
        return out

    def chain(self) -> list:
        """``.a(...).b(...);`` from the first point on."""
        out = []
        while self.peek() == ".":
            self.take()
            name = self.take()
            self.take("(")
            args = []
            while self.peek() != ")":
                args.append(self.value())
                if self.peek() == ",":
                    self.take()
            self.take(")")
            out.append((name, args))
        self.take(";")
        return out

    def body(self) -> list:
        """The statements of a method: chains of calls on the model, and calls of other methods."""
        self.take("{")
        out = []
        while self.peek() != "}":
            line, word = self.line, self.take()
            if word == "return":
                while self.take() != ";":
                    pass
                continue
            if word == "Model":                              # Model model = ...
                word = self.take()
            if self.peek() == "=":                           # model = run2(model)
                self.take()
                word = self.take()
            if self.peek() == ".":
                chain = self.chain()
                if word == "model" and chain:
                    out.append((line, chain))
                elif word != "ModelUtil":
                    raise JavaError(f"line {line}: a call on {word!r}, where only the model is expected")
            elif self.peek() == "(":
                while self.take() != ";":
                    pass
                out.append((line, word))
            else:
                raise JavaError(
                    f"line {line}: a statement beginning with {word!r} is not a call on the model"
                )
        self.take("}")
        return out


def calls(source: str) -> list:
    """The chains of calls on the model in the order in which ``main`` has them carried out."""
    r = _Reader(source)
    while r.peek() != "class":
        if not r.take():
            raise JavaError("this is not a Java file: it holds no class")
    while r.peek() != "{":
        r.take()
    r.take("{")
    methods = {}
    while r.peek() and r.peek() != "}":
        name = ""
        while r.peek() not in ("{", ";", ""):
            if r.peek() == "(" and not name:
                name = r.words[r.at - 1][1]
            r.take()
        if r.peek() == "{" and name:
            methods[name] = r.body()
        elif r.peek() == "{":
            r.skip_block()
        else:
            r.take()
    if not methods:
        raise JavaError("this file holds no method that builds a model")
    out, seen = [], set()

    def follow(name):
        if name in seen:
            return
        seen.add(name)
        for line, chain in methods[name]:
            if isinstance(chain, str):
                if chain not in methods:
                    raise JavaError(f"line {line}: the method {chain}() is not in this file")
                follow(chain)
            else:
                out.append((line, chain))

    for name in ("main", *methods):
        if name in methods:
            follow(name)
    return out
