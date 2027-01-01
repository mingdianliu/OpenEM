# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The plain part of a Python script, followed step by step and never run.

Scripts that drive another program hold a model as calls with numbers, texts and lists, and a little Python
around them: variables, loops over a range or a list, conditions, small functions, texts put together.
:class:`Script` walks through the syntax tree and works out just that, from a fixed list of operations.
Nothing of the script gets to Python: no import, no attribute of a Python object, no call but those listed
here. What is not on the list has the value :class:`Unknown`, which says why, and so has everything made from
it.

What the calls to the other program mean is up to a subclass, by way of :class:`Thing`."""

from __future__ import annotations

import ast
import math
import operator
import re
import string

#: So many steps, and a script is taken to go round in circles.
STEPS = 300_000
#: The longest text or list, and the largest exponent and whole number that are worked out.
LONG, POWER, LARGE = 100_000, 64, 1e30
#: What all texts and lists of a script may hold together, and one value with all that is nested in it.
TOTAL, NESTED = 30_000_000, 1_000_000

_MATH = {n: getattr(math, n) for n in (
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sqrt", "radians", "degrees", "hypot", "floor",
    "ceil", "exp", "log", "log10", "fabs")}
_TYPES = {"int": int, "float": float, "str": str, "list": list, "tuple": tuple, "dict": dict, "bool": bool,
          "set": set}
_CALLS = {"len": len, "abs": abs, "min": min, "max": max, "round": round, "sum": sum, "sorted": sorted,
          "enumerate": lambda v, start=0: list(enumerate(v, start)), "zip": lambda *v: list(zip(*v)),
          "reversed": lambda v: list(v)[::-1], "type": lambda v: type(v), "any": any, "all": all}
_METHODS = {
    str: ("replace", "split", "strip", "lstrip", "rstrip", "lower", "upper", "title", "capitalize",
          "startswith", "endswith", "find", "count", "index", "join"),
    list: ("append", "extend", "insert", "pop", "index", "count", "reverse", "sort", "copy", "remove"),
    tuple: ("index", "count"),
    dict: ("items", "keys", "values", "get", "update", "pop", "copy", "setdefault"),
}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
            ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Is: operator.is_, ast.IsNot: operator.is_not,
            ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_}


class ScriptError(ValueError):
    """A script that cannot be followed."""


class Unknown:
    """A value that was not worked out, and why. ``idle``: it has nothing to do with the model, as a folder or
    a picture, so that what the script does with it does not matter."""

    def __init__(self, why: str, idle: bool = False):
        self.why, self.idle = why, idle


class Thing:
    """Something of the other program. A subclass answers for its attributes, entries and calls."""

    def get(self, script: Script, name: str):
        return Unknown(f"{type(self).__name__.strip('_').lower()}.{name} is not known")

    def set(self, script: Script, name: str, value) -> None:
        raise ScriptError(f"{name} of {type(self).__name__.strip('_').lower()} cannot be set here")

    def item(self, script: Script, key):
        return Unknown(f"the entry {key!r} is not known")

    def put(self, script: Script, key, value) -> None:
        raise ScriptError(f"the entry {key!r} cannot be set here")


class Call(Thing):
    """A function of the other program: ``do(script, arguments, named arguments)``."""

    def __init__(self, do):
        self.do = do


class Module(Thing):
    """Something imported, by its full name. Modules with nothing known about them are idle."""

    def __init__(self, path: str):
        self.path = path

    def get(self, script, name):
        return script.imported(f"{self.path}.{name}")


class _Function:
    def __init__(self, node: ast.FunctionDef, defaults: list):
        self.node, self.defaults = node, defaults


class _Class(Call):
    """A plain class of the script: functions, properties that are only read, and values."""

    def __init__(self, name: str, functions: dict, shown: dict, values: dict):
        super().__init__(self.made)
        self.name, self.functions, self.shown, self.values = name, functions, shown, values

    def made(self, script, a, k):
        new = _Object(self)
        if "__init__" in self.functions:
            out = script.inside(self.functions["__init__"], [new, *a], k)
            if isinstance(out, Unknown):
                return out
        elif a or k:
            raise ScriptError(f"{self.name}() takes no arguments")
        return new


class _Object(Thing):
    def __init__(self, of: _Class):
        self.of, self.own = of, {}

    def get(self, script, name):
        if name in self.of.shown:
            return script.inside(self.of.shown[name], [self], {})
        if name in self.own:
            return self.own[name]
        if name in self.of.functions:
            return Call(lambda s, a, k: s.inside(self.of.functions[name], [self, *a], k))
        return self.of.values.get(name, Unknown(f"{self.of.name}.{name} is not known"))

    def set(self, script, name, value):
        if name in self.of.shown:
            raise ScriptError(f"{self.of.name}.{name} can only be read")
        self.own[name] = value


class _Leave(Exception):
    """A ``break``, ``continue`` or ``return`` on its way out."""

    def __init__(self, kind: str, value=None):
        self.kind, self.value = kind, value


def _wild(v) -> Unknown | None:
    """The first unknown in a value, or None. A few lines can nest a list in itself until nobody comes to its
    end, so this is asked before anything that looks at all of a value."""
    todo, count = [v], 0
    while todo:
        v, count = todo.pop(), count + 1
        if count > NESTED:
            raise ScriptError("the script works with lists that are too large")
        if isinstance(v, Unknown):
            return v
        if isinstance(v, (list, tuple, set, dict)):
            todo.extend([*(v.values() if isinstance(v, dict) else v)][::-1])
    return None


class Script:
    """Follows a script from its first line to its last. ``refuse(line, why)`` is called where something that
    may belong to the model is not understood."""

    def __init__(self, text: str, refuse):
        try:
            self.tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError) as e:
            raise ScriptError(f"this is no Python script: {e}") from None
        self.refuse, self.count, self.held, self.deep, self.line = refuse, 0, 0, 0, ""
        self.globals: dict = {}

    def follow(self) -> None:
        try:
            self.block(self.tree.body, self.globals)
        except _Leave:
            raise ScriptError("a return or a break where there is nothing to leave") from None
        except RecursionError:
            raise ScriptError("the script goes too deep") from None

    def imported(self, path: str):
        """What an imported name stands for."""
        top, _, name = path.rpartition(".")
        if top in ("math", "numpy"):
            if name in ("pi", "e"):
                return getattr(math, name)
            if name in _MATH:
                return Call(lambda s, a, k: _MATH[name](*a, **k))
        return Unknown(f"{path} is not followed", idle=True)

    # -- statements ---------------------------------------------------------------------------

    def block(self, body: list, names: dict) -> None:
        for node in body:
            self.count += 1
            if self.count > STEPS:
                raise ScriptError(f"the script takes more than {STEPS} steps")
            do = getattr(self, "on_" + type(node).__name__, None)
            line, self.line = self.line, self.told(node)
            try:
                if do is None:
                    self.skip([node], names, f"{type(node).__name__.lower()} is not followed")
                else:
                    do(node, names)
            finally:
                self.line = line

    @staticmethod
    def told(node) -> str:
        text = ast.unparse(node).split("\n")[0]
        return f"line {node.lineno}: {text if len(text) < 90 else text[:87] + '...'}"

    def skip(self, body: list, names: dict, why: str) -> None:
        """Pass over statements that cannot be followed: what they set is unknown from here on, and where they
        call something of the model that is said."""
        for node in (n for b in body for n in ast.walk(b)):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names[node.id] = Unknown(why)
            elif isinstance(node, ast.Call):
                root = node.func
                while isinstance(root, (ast.Attribute, ast.Call, ast.Subscript)):
                    root = root.func if isinstance(root, ast.Call) else root.value
                of = names.get(root.id, self.globals.get(root.id)) if isinstance(root, ast.Name) else None
                if isinstance(of, Module):
                    of = self.imported(f"{of.path}.call")
                if isinstance(of, (Thing, _Function)) and not self.idle(node, names):
                    self.refuse(self.told(node), why)

    def idle(self, node: ast.Call, names: dict) -> bool:
        """Whether a call that is passed over would have left the model as it is."""
        return False

    def on_Expr(self, node, names):
        self.value(node.value, names)

    def on_Pass(self, node, names):
        pass

    on_Assert = on_Delete = on_Global = on_Nonlocal = on_Pass

    def on_Import(self, node, names):
        for a in node.names:
            top = a.name.split(".")[0]
            names[a.asname or top] = self._named(a.name if a.asname else top)

    def on_ImportFrom(self, node, names):
        for a in node.names:
            names[a.asname or a.name] = self._named(f"{node.module}.{a.name}")

    def _named(self, path):
        found = self.imported(path)
        return Module(path) if isinstance(found, Unknown) else found

    def on_FunctionDef(self, node, names):
        names[node.name] = _Function(node, [self.value(d, names) for d in node.args.defaults])

    def on_ClassDef(self, node, names):
        functions, shown, values = {}, {}, {}
        for n in node.body:
            marks = [d.id if isinstance(d, ast.Name) else "" for d in getattr(n, "decorator_list", ())]
            if isinstance(n, ast.FunctionDef) and marks in ([], ["property"]):
                inner = {}
                self.on_FunctionDef(n, inner)
                (shown if marks else functions).update(inner)
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                self.block([n], values)
            elif not isinstance(n, ast.Pass) and not (
                    isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)):
                break
        else:
            if not node.bases and not node.keywords and not node.decorator_list:
                names[node.name] = _Class(node.name, functions, shown, values)
                return
        names[node.name] = Unknown(f"the class {node.name} is not one that is followed")

    def on_Return(self, node, names):
        raise _Leave("return", self.value(node.value, names) if node.value else None)

    def on_Break(self, node, names):
        raise _Leave("break")

    def on_Continue(self, node, names):
        raise _Leave("continue")

    def on_If(self, node, names):
        on = self.value(node.test, names)
        if (u := _wild(on)) or isinstance(on, Thing):
            self.skip(node.body + node.orelse, names, "it depends on something that is not known: "
                      + (u.why if u else "a part of the program"))
        else:
            self.block(node.body if on else node.orelse, names)

    def on_For(self, node, names):
        rows = self.value(node.iter, names)
        if isinstance(rows, (Unknown, Thing)):
            self.skip([node], names, "it goes over something that is not known"
                      + (f": {rows.why}" if isinstance(rows, Unknown) else ""))
            return
        if not isinstance(rows, (list, tuple, dict, set, str, range)):
            raise ScriptError(f"{self.line}: nothing to go over")
        for row in list(rows):
            self.assign(node.target, row, names)
            if self._round(node.body, names):
                return
        self.block(node.orelse, names)

    def on_While(self, node, names):
        while True:
            on = self.value(node.test, names)
            if _wild(on):
                self.skip([node], names, f"it depends on something that is not known: {_wild(on).why}")
                return
            if not on or self._round(node.body, names):
                return
            self.count += 1

    def _round(self, body, names) -> bool:
        """Go once through a loop; whether that left it."""
        try:
            self.block(body, names)
        except _Leave as e:
            if e.kind == "return":
                raise
            return e.kind == "break"
        return False

    def on_With(self, node, names):
        for item in node.items:
            v = self.value(item.context_expr, names)
            if item.optional_vars is not None:
                self.assign(item.optional_vars, v, names)
        self.block(node.body, names)

    def on_Try(self, node, names):
        self.block(node.body + node.orelse + node.finalbody, names)

    def on_Assign(self, node, names):
        v = self.value(node.value, names)
        for target in node.targets:
            self.assign(target, v, names)

    def on_AnnAssign(self, node, names):
        if node.value is not None:
            self.assign(node.target, self.value(node.value, names), names)

    def on_AugAssign(self, node, names):
        now = ast.copy_location(ast.BinOp(node.target, node.op, node.value), node)
        self.assign(node.target, self.value(now, names), names)

    def assign(self, target, v, names) -> None:
        if isinstance(target, ast.Name):
            names[target.id] = v
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(v, (list, tuple)) and len(v) == len(target.elts) and not any(
                    isinstance(t, ast.Starred) for t in target.elts):
                for t, x in zip(target.elts, v):
                    self.assign(t, x, names)
            else:
                u = v if isinstance(v, Unknown) else Unknown("a list of another length")
                for t in target.elts:
                    self.assign(t.value if isinstance(t, ast.Starred) else t, u, names)
        elif isinstance(target, (ast.Attribute, ast.Subscript)):
            of = self.value(target.value, names)
            key = target.attr if isinstance(target, ast.Attribute) else self.value(target.slice, names)
            try:
                if isinstance(of, Thing):
                    (of.set if isinstance(target, ast.Attribute) else of.put)(self, key, v)
                elif isinstance(of, (list, dict)) and isinstance(target, ast.Subscript) and not _wild(key):
                    of[key] = v
                elif not (isinstance(of, Unknown) and of.idle):
                    self.refuse(self.line, of.why if isinstance(of, Unknown) else "it cannot be set")
            except (ScriptError, TypeError, IndexError, KeyError, ValueError) as e:
                self.refuse(self.line, str(e))

    # -- values -------------------------------------------------------------------------------

    def look(self, name: str, names: dict):
        for scope in (names, self.globals):
            if name in scope:
                return scope[name]
        if name in _TYPES:
            return _TYPES[name]
        if name in _CALLS or name in ("range", "print", "isinstance", "str"):
            return Call(lambda s, a, k: s.plain(name, a, k))
        return Unknown(f"{name} is not known",
                       idle=name in ("open", "input", "exit", "quit", "__name__", "__file__"))

    def value(self, node, names: dict):
        self.count += 1
        if self.count > STEPS:
            raise ScriptError(f"the script takes more than {STEPS} steps")
        do = getattr(self, "of_" + type(node).__name__, None)
        if do is None:
            return Unknown(f"{type(node).__name__.lower()} is not followed")
        try:
            return do(node, names)
        except (TypeError, ValueError, ZeroDivisionError, IndexError, KeyError, OverflowError,
                AttributeError) as e:
            if isinstance(e, ScriptError):
                raise
            return Unknown(f"{ast.unparse(node)[:60]}: {e}")

    def of_Constant(self, node, names):
        return node.value

    def of_Name(self, node, names):
        return self.look(node.id, names)

    def _rows(self, nodes, names) -> list:
        out = []
        for n in nodes:
            v = self.value(n.value if isinstance(n, ast.Starred) else n, names)
            if isinstance(n, ast.Starred):
                if isinstance(v, Unknown):
                    return [v]
                out.extend(v)
            else:
                out.append(v)
        return out

    def of_List(self, node, names):
        return self._rows(node.elts, names)

    def of_Tuple(self, node, names):
        return tuple(self._rows(node.elts, names))

    def of_Set(self, node, names):
        out = self._rows(node.elts, names)
        return _wild(out) or set(out)

    def of_Dict(self, node, names):
        out = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                out.update(self.value(v, names))
            else:
                key = self.value(k, names)
                if u := _wild(key):
                    return u
                out[key] = self.value(v, names)
        return out

    def of_BinOp(self, node, names):
        a, b = self.value(node.left, names), self.value(node.right, names)
        if u := _wild(a) if isinstance(a, Unknown) else _wild(b) if isinstance(b, Unknown) else None:
            return u
        if isinstance(a, Thing) or isinstance(b, Thing) or type(node.op) not in _BINARY:
            return Unknown(f"{ast.unparse(node)[:60]} is not followed")
        if isinstance(node.op, ast.Pow) and (abs(b) > POWER or abs(a) > LARGE):
            raise ValueError("too large")
        if isinstance(node.op, ast.Mult):
            size = [len(x) * y for x, y in ((a, b), (b, a)) if isinstance(x, (str, list, tuple))
                    and isinstance(y, int)]
            if max(size, default=0) > LONG:
                raise ValueError("too long")
        if isinstance(node.op, ast.Mod) and isinstance(a, str):
            if re.search(r"\d{3}|\*", a):
                raise ValueError("a format that is too wide")
            if u := _wild(b):
                return u
        return self._fits(_BINARY[type(node.op)](a, b))

    def _fits(self, v):
        if isinstance(v, (str, list, tuple)):
            self._room(len(v))
            self.held += len(v)
        if isinstance(v, int) and v.bit_length() > 256:
            raise ValueError("too large")
        return v

    def _room(self, size: int) -> None:
        """Whether a text or a list of this length may be made."""
        if size > LONG:
            raise ValueError("too long")
        if self.held + size > TOTAL:
            raise ScriptError("the script works with lists that are too large")

    def of_UnaryOp(self, node, names):
        v = self.value(node.operand, names)
        if isinstance(v, Unknown):
            return v
        if isinstance(v, Thing) or type(node.op) not in _UNARY:
            return Unknown(f"{ast.unparse(node)[:60]} is not followed")
        return _UNARY[type(node.op)](v)

    def of_BoolOp(self, node, names):
        for n in node.values:
            v = self.value(n, names)
            if isinstance(v, Unknown):
                return v
            if bool(v) != isinstance(node.op, ast.And):
                return v
        return v

    def of_Compare(self, node, names):
        left = self.value(node.left, names)
        for op, n in zip(node.ops, node.comparators):
            right = self.value(n, names)
            if isinstance(op, (ast.Is, ast.IsNot)) and right is None and not isinstance(left, Unknown):
                ok = (left is None) == isinstance(op, ast.Is)
            elif u := _wild(left) or _wild(right):
                return u
            else:
                ok = _COMPARE[type(op)](left, right)
            if not ok:
                return False
            left = right
        return True

    def of_IfExp(self, node, names):
        on = self.value(node.test, names)
        return on if isinstance(on, Unknown) else self.value(node.body if on else node.orelse, names)

    def of_JoinedStr(self, node, names):
        out = ""
        for n in node.values:
            v = self.value(n, names)
            if isinstance(v, Unknown):
                return v
            self._room(len(out) + len(v))
            out += v
        return self._fits(out)

    def of_FormattedValue(self, node, names):
        v = self.value(node.value, names)
        how = self.value(node.format_spec, names) if node.format_spec else ""
        if isinstance(v, Unknown) or isinstance(how, Unknown):
            return v if isinstance(v, Unknown) else how
        return self.text(repr(v) if node.conversion == ord("r") else v, how)

    def text(self, v, how="") -> str:
        """A value as a text, in a format that is not too wide."""
        if u := _wild(v):
            raise ValueError(u.why)
        if isinstance(v, Thing):
            name = v.get(self, "name")
            if not isinstance(name, str):
                raise ValueError("a part of the program as a text")
            v = name
        if re.search(r"\d{3}", how):
            raise ValueError("a format that is too wide")
        return format(v, how) if how else str(v)

    def of_Subscript(self, node, names):
        of = self.value(node.value, names)
        if isinstance(of, Unknown):
            return of
        if isinstance(node.slice, ast.Slice):
            ends = [self.value(n, names) if n else None for n in (node.slice.lower, node.slice.upper,
                                                                 node.slice.step)]
            return _wild(ends) or of[slice(*ends)]
        key = self.value(node.slice, names)
        if u := _wild(key):
            return u
        return of.item(self, key) if isinstance(of, Thing) else of[key]

    def of_Attribute(self, node, names):
        of = self.value(node.value, names)
        if isinstance(of, Unknown):
            return of if of.idle else Unknown(f"{of.why}, so its {node.attr} is not")
        if isinstance(of, Thing):
            return of.get(self, node.attr)
        for kind, known in _METHODS.items():
            if type(of) is kind and node.attr in known:
                return Call(lambda s, a, k: s.method(of, node.attr, a, k))
        if type(of) is str and node.attr == "format":
            return Call(lambda s, a, k: s.formatted(of, a, k))
        return Unknown(f"{type(of).__name__}.{node.attr} is not followed")

    def method(self, of, name, a, k):
        if name not in ("append", "extend", "insert"):       # the others compare what they are given
            _wild(of)
            if (u := _wild(a)) and not isinstance(of, dict):
                return u
        if name == "join":
            self._room(sum(map(len, a[0])) + len(of) * len(a[0]))
        elif name == "replace":
            self._room((len(of) + 1) * max(1, len(a[1])))
        elif name == "extend":
            self._room(len(of) + len(a[0]))
        out = getattr(of, name)(*a, **k)                     # a name of the list above, of a plain value
        return list(out) if name in ("items", "keys", "values") else self._fits(out)

    def formatted(self, pattern: str, a, k):
        out, count = "", 0
        for text, field, how, conversion in string.Formatter().parse(pattern):
            out += text
            self._room(len(out))
            if field is None:
                continue
            if conversion or "{" in (how or ""):
                raise ValueError("a format that is not followed")
            if field == "":
                field, count = str(count), count + 1
            v = a[int(field)] if field.isdigit() else k[field]   # a field as "0.name" is in neither
            if isinstance(v, Unknown):
                return v
            out += self.text(v, how or "")
        return self._fits(out)

    def _comprehension(self, node, names, make) -> Unknown | None:
        """Call ``make`` for every round of the loops in a list written in one line."""
        inner = dict(names)

        def loop(rest):
            if not rest:
                make(inner)
                return None
            rows = self.value(rest[0].iter, inner)
            if isinstance(rows, (Unknown, Thing)):
                return rows if isinstance(rows, Unknown) else Unknown("a list that is not known")
            for row in list(rows):
                self.assign(rest[0].target, row, inner)
                on = [self.value(t, inner) for t in rest[0].ifs]
                if u := _wild(on):
                    return u
                if all(on) and (u := loop(rest[1:])):
                    return u
            return None

        return loop(node.generators)

    def of_ListComp(self, node, names):
        out = []
        u = self._comprehension(node, names, lambda inner: out.append(self.value(node.elt, inner)))
        return u or self._fits(out)

    of_GeneratorExp = of_ListComp

    def of_DictComp(self, node, names):
        out = {}
        return self._comprehension(node, names, lambda inner: out.__setitem__(
            self.value(node.key, inner), self.value(node.value, inner))) or out

    # -- calls --------------------------------------------------------------------------------

    def of_Call(self, node, names):
        what = self.value(node.func, names)
        a = self._rows(node.args, names)
        k = {}
        for word in node.keywords:
            v = self.value(word.value, names)
            if word.arg is None:
                k.update(v if isinstance(v, dict) else {"**": v})
            else:
                k[word.arg] = v
        if isinstance(what, Unknown):
            if not what.idle:
                self.refuse(self.told(node), what.why)
            return Unknown(what.why, what.idle)
        if isinstance(what, type):
            return self.plain(what.__name__, a, k)
        if isinstance(what, _Function):
            return self.inside(what, a, k)
        if isinstance(what, Call):
            line, self.line = self.line, self.told(node)
            try:
                return what.do(self, a, k)
            except ScriptError as e:
                self.refuse(self.line, str(e))
                return Unknown(str(e))
            finally:
                self.line = line
        return Unknown(f"{ast.unparse(node.func)[:60]} cannot be called")

    def plain(self, name: str, a, k):
        """A function that every script has."""
        if name == "print":
            return None
        if name == "str":
            return self.text(*a) if a else ""
        if name == "isinstance":
            kinds = a[1] if isinstance(a[1], tuple) else (a[1],)
            return a[0] if isinstance(a[0], Unknown) else any(type(a[0]) is t for t in kinds)
        if u := _wild(a) or _wild(k):
            return u
        if name == "range":
            if len(r := range(*a)) > LONG:
                raise ValueError("too long")
            return r
        if any(isinstance(v, Thing) for v in a) and name not in ("list", "tuple", "type"):
            return Unknown(f"{name}() of a part of the program")
        return self._fits({**_TYPES, **_CALLS}[name](*a, **k))

    def inside(self, f: _Function, a, k):
        """Follow a function of the script."""
        args = f.node.args
        if args.vararg or args.kwarg or args.posonlyargs or args.kwonlyargs:
            raise ScriptError(f"{f.node.name}() takes its arguments in a way that is not followed")
        names = [x.arg for x in args.args]
        mine = dict(zip(names[len(names) - len(f.defaults):], f.defaults))
        mine.update(zip(names, a))
        mine.update(k)
        if set(mine) != set(names) or len(a) > len(names):
            return Unknown(f"{f.node.name}() with other arguments than it takes")
        self.deep += 1
        if self.deep > 30:
            raise ScriptError(f"{f.node.name}() calls itself too often")
        try:
            self.block(f.node.body, mine)
        except _Leave as e:
            return e.value
        finally:
            self.deep -= 1
        return None
