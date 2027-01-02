# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The model that a list of calls builds: a tree of features with their settings, as plain data.

COMSOL's Java files say what was done, not what came out. :func:`grow` carries the calls out on a tree of
:class:`Node`, which knows nothing about geometry or physics: a feature is created, its settings are set and
changed, it is copied, moved, switched off or removed. ``study`` says at which solution to stop: what a file
does to the model after its first study belongs to the next one.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

#: Calls that solve: they end one study.
SOLVING = {"sol": ("runAll", "runFromTo", "run"), "study": ("run",), "batch": ("run",)}
#: Lists of features. Their name without a tag and ``create`` makes a feature, their name with a tag finds it.
LISTS = {
    "component",
    "geom",
    "feature",
    "physics",
    "material",
    "propertyGroup",
    "func",
    "variable",
    "selection",
    "coordSystem",
    "mesh",
    "study",
    "sol",
    "param",
    "view",
    "result",
    "probe",
    "cpl",
    "common",
    "batch",
    "multiphysics",
    "nodeGroup",
    "measure",
    "localParam",
    "inputParam",
    "prop",
    "field",
    "pair",
    "hideEntities",
    "hideObjects",
    "camera",
    "axis",
    "info",
    "export",
    "numerical",
    "table",
    "dataset",
    "evaluationGroup",
    "stat",
    "cleanup",
    "massProperties",
    "extraDim",
    "ode",
    "elem",
    "group",
}
#: Calls on what only shows results or groups features: they say nothing about the model.
DISPLAY = {"result", "view", "nodeGroup", "batch", "sol", "measure", "setShowInParamSel"}
#: What only holds what was created: everything else has features of its own from the start, such as the
#: perfect conductor on the outer faces or the first group of a material, and they are used without being
#: created.
CREATED = {"component", "geom"}
#: Calls on a geometry that do not change it.
SILENT = {"run", "runPre", "label", "geomRep", "lengthUnit", "angularUnit", "descr", "repairTolType"}
#: Calls that say what a selection holds.
CHOOSING = {"set", "add", "remove", "named", "all", "geom", "clear", "init", "allGeom", "allVoids", "inherit"}
#: The commands of a physics that cut the geometry in two along a plane of symmetry, such as
#: PMCZXSymmetryPlane: the wall, and the two axes that lie in the plane.
SYMMETRY = re.compile(r"(PEC|PMC)([XYZ])([XYZ])SymmetryPlane")
#: What holds a list of selections. Everything else has selections of its own.
WITH_SELECTIONS = {"model", "component", "geom"}


class TreeError(ValueError):
    """A call that does not fit the tree, such as a setting of a feature that was never created."""


@dataclass
class Chosen:
    """What a selection names: numbers, objects, another selection, or everything."""
    items: list = field(default_factory=list)
    named: str = ""
    dimension: int | None = None
    every: bool = False
    voids: bool = False                                   # the space around the bodies, and their hollows
    halved: bool = False                                  # numbers of a geometry that a command cut in two
    extra: list = field(default_factory=list)            # calls on it that are kept as they are
    version: int = 0                                      # the state of the geometry when it was set

    def __bool__(self) -> bool:
        return bool(self.items or self.named or self.every or self.voids or self.extra)


@dataclass
class Node:
    """One feature: its place (``kind``, ``tag``), its type, its settings and what hangs below it."""
    kind: str
    tag: str = ""
    type: str = ""
    dimension: object = None
    label: str = ""
    active: bool = True
    settings: dict = field(default_factory=dict)
    selections: dict = field(default_factory=dict)
    lists: dict = field(default_factory=dict)             # name of a list -> {tag: Node}
    extra: list = field(default_factory=list)             # other calls: (method, arguments)
    line: int = 0
    built: str = ""                                       # of a geometry: up to which feature it is built
    solved: str = ""                                      # of the model: the study that is solved

    def all(self, name: str) -> dict:
        return self.lists.setdefault(name, {})

    def features(self, *types) -> list:
        """The active features of these types (of all types without one), in their order."""
        return [n for n in self.all("feature").values() if n.active and (not types or n.type in types)]

    def commands(self) -> list:
        """The names of the commands of the program that were run on it, as by a button of its window."""
        return [str(args[0]) for name, args in self.extra if name == "runCommand" and args]

    def called(self, method: str):
        """The arguments of the last other call of this name; None without one."""
        return next((args for name, args in reversed(self.extra) if name == method), None)

    def get(self, name: str, default=None):
        """A setting. Entries set one by one are put over the default."""
        v = self.settings.get(name, default)
        if isinstance(v, Entries):
            base = list(default) if isinstance(default, (list, tuple)) else []
            return v.over(base)
        return v

    @property
    def name(self) -> str:
        return f"{self.label} ({self.tag})" if self.label else self.tag


class Entries(dict):
    """Entries of a list that were set one by one: ``{(row,) or (row, column): value}``."""

    def over(self, base: list) -> list:
        out = copy.deepcopy(base)
        for place, value in self.items():
            row = out
            for depth, i in enumerate(place):
                while len(row) <= i:
                    row.append([] if depth + 1 < len(place) else "0")
                if depth + 1 < len(place):
                    if not isinstance(row[i], list):
                        row[i] = [row[i]]
                    row = row[i]
                else:
                    row[i] = value
        return out


def grow(calls, study: int = 1) -> tuple:
    """``(model, solved, geometries)``: the tree as it is when study number ``study`` is solved (0: after the
    last call), how many studies were solved up to there, and the states of the geometry that selections refer
    to, the last one being that of the tree."""
    model, solved, state = Node("model"), 0, State()
    last, of = "", {}                                        # the study at work, and the one of each solution
    for line, chain in calls:
        (first, args), (method, more) = chain[0], chain[-1]
        if first == "study" and len(chain) == 2 and method in ("createAutoSequences", "run"):
            last = str(args[0])
        elif first == "sol" and len(chain) == 2 and args:
            of.setdefault(str(args[0]), last)
            if method == "study":
                of[str(args[0])] = str(more[0])
        if first in SOLVING and len(chain) == 2 and method in SOLVING[first]:
            solved += 1
            model.solved = of[str(args[0])] if first == "sol" else last
            if solved == study:
                break
            continue
        if any(name in DISPLAY for name, _ in chain):
            continue
        try:
            state.carry_out(model, line, chain)
        except TreeError as e:
            raise TreeError(f"line {line}: {e}") from None
    state.now(model)
    return model, solved, state.geometries


def _flat(args) -> list:
    return [x for a in args for x in (a if isinstance(a, list) else [a])]


class State:
    """Keeps the geometries that a file goes through. A selection by number means the geometry of its moment:
    when a file changes the geometry afterwards, COMSOL follows the selected parts, and so has to whoever
    reads the numbers."""

    def __init__(self):
        self.changed = False                                 # since the last copy
        self.halved = False                                  # by a command for a plane of symmetry
        # {component: {tag: Node}} and parts, one per state
        self.geometries = []

    def now(self, model: Node) -> int:
        """The number of the present state of the geometry; it is kept when something first refers to it."""
        if self.changed or not self.geometries:
            self.geometries.append(copy.deepcopy({
                "": model.all("geom"), **{t: c.all("geom") for t, c in model.all("component").items()}}))
            self.changed = False
        return len(self.geometries) - 1

    def carry_out(self, model: Node, line: int, chain: list) -> None:
        node, at, n = model, None, 0
        # ``node`` is the feature reached so far; ``at`` the list, when the last step named a list only
        geometry = any(name == "geom" for name, _ in chain[:-1]) and not any(
            name in ("selection", "measure", "view", "mesh", "physics", "result") for name, _ in chain[:-1])
        while n < len(chain):
            name, args = chain[n]
            last = n == len(chain) - 1
            owner = at[0] if at else node
            if name == "selection" and owner.kind not in WITH_SELECTIONS and not last:
                chosen = owner.selections.setdefault(args[0] if args else "", Chosen())
                for method, more in chain[n + 1:]:
                    self._choose(model, chosen, method, more)
                return
            if name in LISTS and not last:
                at = None
                if args:
                    node = self._find(node, name, args[0], line)
                elif name == "geom" and node.kind == "feature":
                    node = self._plane(node)
                else:
                    at = (node, name)
                n += 1
                continue
            if not last:
                raise TreeError(f"the call {name}() is not known")
            self._act(model, node, at, name, args, line)
            if geometry and name not in SILENT:
                self.changed = True
            n += 1

    @staticmethod
    def _plane(feature: Node) -> Node:
        """The plane geometry of a work plane."""
        plane = feature.all("plane")
        return plane.setdefault("", Node("plane", feature.tag, "WorkPlane"))

    @staticmethod
    def _find(node: Node, name: str, tag, line: int) -> Node:
        rows = node.all(name)
        if tag not in rows:
            if name in CREATED or name == "feature" and node.kind in ("geom", "plane"):
                raise TreeError(f"{name}({tag!r}) is used and was never created")
            rows[tag] = Node(name, str(tag), line=line)
        return rows[tag]

    def _choose(self, model: Node, chosen: Chosen, method: str, args: list) -> None:
        flat = _flat(args)
        if method in ("set", "named", "all", "clear", "init"):
            chosen.voids = False
        if method == "set":
            chosen.items, chosen.named, chosen.every = flat, "", False
        elif method == "add":
            chosen.items = chosen.items + [x for x in flat if x not in chosen.items]
        elif method == "remove":
            chosen.items = [x for x in chosen.items if x not in flat]
        elif method == "named":
            chosen.items, chosen.named, chosen.every = [], str(args[0]), False
        elif method == "all":
            chosen.items, chosen.named, chosen.every = [], "", True
        elif method == "geom":                               # geom(tag, dimension), or geom(tag)
            chosen.dimension = next((a for a in args if isinstance(a, int)), chosen.dimension)
        elif method == "clear":
            chosen.items, chosen.named, chosen.every = [], "", False
        elif method == "init":
            chosen.dimension = args[0] if args else chosen.dimension
            chosen.items, chosen.named, chosen.every = [], "", False
        elif method == "allVoids":
            chosen.voids = True
        elif method in ("inherit", "embedded"):
            pass
        else:
            chosen.extra.append((method, args))
        if any(isinstance(i, int) for i in chosen.items):
            chosen.version, chosen.halved = self.now(model), self.halved

    def _act(self, model: Node, node: Node, at, name: str, args: list, line: int) -> None:
        if at is not None:
            owner, rows = at[0], at[0].all(at[1])
            kind = at[1]
        else:
            owner, rows, kind = node, None, ""
        if name == "create":
            if rows is None:                                 # geom("geom1").create(...): a feature of it
                kind, rows = "feature", node.all("feature")
            made = rows[args[0]] = Node(
                kind,
                args[0],
                str(args[1]) if len(args) > 1 and not isinstance(args[1], (bool, int)) else "",
                args[2]
                if len(args) > 2
                else next((a for a in args[1:] if isinstance(a, int) and not isinstance(a, bool)), None),
                line=line,
            )
            if kind == "geom":                               # every geometry ends with the step that joins it
                made.all("feature")["fin"] = Node("feature", "fin", "Finalize", line=line)
            elif kind == "feature":
                self._place(owner, rows, args[0])
        elif name in ("duplicate", "copy") and rows is not None and len(args) >= 2:
            source = self._source(model, rows, args[1])
            if source is None:
                if owner.kind in ("geom", "plane"):
                    raise TreeError(f"{args[1]!r} is copied and was never created")
                source = Node(kind, type="", extra=[("copy of", [args[1]])])
            twin = copy.deepcopy(source)
            twin.tag, twin.line = args[0], line
            rows[args[0]] = twin
            if kind == "feature":
                self._place(owner, rows, args[0])
        elif name == "createAfter":
            before, built = list(rows if rows is not None else node.all("feature")), owner.built
            self._act(model, node, at or (node, "feature"), "create", args[:2], line)
            owner.built = built
            rows = (at or (node, "feature"))[0].all((at or (node, "feature"))[1])
            place = before.index(args[2]) + 1 if args[2] in before else len(before)
            self._order(rows, args[0], place)
        elif name == "remove" and rows is not None:
            for tag in _flat(args):
                rows.pop(tag, None)
                if kind == "param":
                    owner.all("param").get("default", Node("param")).settings.pop(tag, None)
        elif name == "move" and rows is not None and len(args) == 2:
            self._order(rows, args[0], int(args[1]))
        elif name == "rename" and rows is not None and len(args) == 2 and args[0] in rows:
            keys = [(args[1] if k == args[0] else k, v) for k, v in rows.items()]
            rows.clear()
            rows.update(keys)
            rows[args[1]].tag = args[1]
        elif node.kind == "selection" and at is None and name in CHOOSING and not (args and isinstance(
                args[0], str) and name not in ("geom", "named")):
            self._choose(model, node.selections.setdefault("", Chosen()), name, args)
        elif name in ("set", "setIndex", "setEntry", "remove", "rename", "clear"):
            if rows is not None:                             # param().set(...), prop().set(...)
                node = rows.setdefault("default", Node(kind, "default", line=line))
            self._set(node, name, args)
        elif name in ("run", "runPre") and at is None and node.kind in ("geom", "plane"):
            tags = list(node.all("feature"))
            node.built = str(args[0]) if args else "fin"
            if name == "runPre" and node.built in tags:
                node.built = tags[max(tags.index(node.built) - 1, 0)]
        elif name == "label" and at is None:
            node.label = str(args[0])
        elif name == "active" and at is None:
            node.active = bool(args[0]) if args else True
        else:
            owner.extra.append((name, args) if at is None else (f"{kind}.{name}", args))
            self.halved |= name == "runCommand" and bool(SYMMETRY.fullmatch(str(args[0]) if args else ""))

    @staticmethod
    def _source(model, rows, tag) -> Node | None:
        if tag in rows:
            return rows[tag]
        # copied from another feature, "emw/lport1", or from another study, "std1/eig"
        for part in (*model.all("component").values(), model):
            words = str(tag).split("/")
            for kind in part.lists.values():
                if words[0] in kind and len(words) > 1 and words[-1] in kind[words[0]].all("feature"):
                    return kind[words[0]].all("feature")[words[-1]]
                if words[0] in kind and len(words) == 1:
                    return kind[words[0]]
        return None

    def _place(self, owner: Node, rows: dict, tag: str) -> None:
        """Where a new feature of a geometry goes: behind the one up to which it is built, and before the step
        that ends it."""
        if owner.kind not in ("geom", "plane") or tag == "fin":
            return
        others = [k for k in rows if k not in ("fin", tag)]
        self._order(rows, tag, others.index(owner.built) + 1 if owner.built in others else len(others))
        if "fin" in rows:
            rows["fin"] = rows.pop("fin")
        owner.built = tag

    @staticmethod
    def _order(rows: dict, tag: str, place: int) -> None:
        if tag not in rows:
            raise TreeError(f"{tag!r} is moved and was never created")
        node = rows.pop(tag)
        items = list(rows.items())
        items.insert(place, (tag, node))
        rows.clear()
        rows.update(items)

    @staticmethod
    def _set(node: Node, name: str, args: list) -> None:
        s = node.settings
        if name == "set":
            if len(args) < 2:
                s.update(dict.fromkeys(args, True))
            elif node.kind in ("param", "localParam", "inputParam", "variable"):
                s[args[0]] = args[1]                         # the third argument describes it
            else:
                s[args[0]] = args[1] if len(args) == 2 else args[1:]
        elif name == "setIndex":
            places = tuple(int(i) for i in args[2:])
            old = s.get(args[0])
            new = Entries({places: args[1]})
            if isinstance(old, Entries):
                old.update(new)
            else:
                s[args[0]] = new.over(old) if isinstance(old, list) else new
        elif name == "setEntry":
            old = s.get(args[0])
            s[args[0]] = {
                **(old if isinstance(old, dict) and not isinstance(old, Entries) else {}),
                args[1]: args[2],
            }
        elif name == "remove":
            for tag in _flat(args):
                s.pop(tag, None)
        elif name == "rename":
            s[args[1]] = s.pop(args[0], None)
        elif name == "clear":
            s.clear()
