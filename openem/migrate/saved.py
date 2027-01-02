# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Whether the geometry that COMSOL saved with a model is that of its parameters.

After a parametric sweep the file holds the geometry of the last value and the parameters as they were before.
Next to every step stand the numbers that it was built with, so :func:`otherwise` can tell. The geometry is
then drawn again from its steps, with two checks. With the old numbers in them (:func:`as_it_was`) the steps
have to give the geometry in the file (:func:`same_shape`): they are carried out here as COMSOL does it. And
with the parameters of the model every part must still have its place among the others and the number that it
had (:func:`counted_alike`): selections by number in the file belong to the saved geometry."""

from __future__ import annotations

import copy
import itertools
import math
import re

import numpy as np

from .expressions import ExpressionError, Names, Value
from .tree import Node

#: How a message about a saved geometry begins that does not belong to the parameters.
OLDER = "the geometry saved with the model is not that of its parameters, as a sweep leaves it"
#: What is left of a length, a part of itself, when COMSOL writes it with four digits.
CLOSE = 1e-3


def steps(geom: Node) -> list:
    """The steps of a geometry that are carried out, and those on its work planes."""
    own = [f for f in geom.all("feature").values() if f.active]
    return own + [f for w in own for p in w.all("plane").values() for f in p.all("feature").values()
                  if f.active]


def _flat(given) -> list:
    """The entries of a setting one after the other: of one value, a list, a table or a list with names."""
    rows = given.values() if isinstance(given, dict) else given
    return [x for row in rows for x in _flat(row)] if isinstance(given, (dict, list)) else [given]


def _refilled(given, values):
    """The same setting with others in the places of its entries."""
    if isinstance(given, dict):
        return {k: _refilled(v, values) for k, v in given.items()}
    return [_refilled(v, values) for v in given] if isinstance(given, list) else next(values)


def _values(geom: Node, names: Names):
    """For every setting that is a number, or several: the step, its name, the values that its expressions now
    give and the rows of numbers that it may have been built with."""
    number = r"-?\d+(?:\.\d+)?(?:E-?\d+)?"
    for f in steps(geom):
        key, others, _ = f.called("built") or ("", [], False)
        for name, given in f.settings.items() if key else ():
            if f.type == "Array" and name == "size":         # what an older version had for the next two
                continue
            given = [str(x) for x in _flat(given)]
            try:                                             # one text may hold a list
                now = names.list(given[0]) if len(given) == 1 else [names(x) for x in given]
            except ExpressionError:                          # a word, or a name from elsewhere
                continue
            longer = [x for x in (*f.settings, *others) if x.endswith(name) and x != name]
            rows = [[float(x) for x in m[1].split("|")][:len(now)]
                    for m in re.finditer(rf"{re.escape(name)}({number}(?:\|{number})*)", key)
                    if not any(key.endswith(x, 0, m.start(1)) for x in longer)]
            rows = [row for row in rows if len(row) == len(now)]
            if now and rows and any(re.search(r"(?<![\w.])[A-Za-z_]", x) for x in given):
                yield f, name, now, rows


def _written(value, length: float) -> tuple:
    """The ways in which the file may have a value: in SI units, in the unit of the geometry, in degrees."""
    number = float(np.real(value.number))
    return number, number / length, math.degrees(number), number * length


def _fits(now: list, row: list, length: float) -> bool:
    return all(any(math.isclose(x, was, rel_tol=CLOSE, abs_tol=1e-12) for x in _written(v, length))
               for v, was in zip(now, row))


def otherwise(geom: Node, names: Names, unit: str) -> list:
    """The settings that COMSOL built with other numbers than their expressions now give: the step, the name,
    the values now and the numbers then."""
    length = names(f"1[{unit}]").number
    return [(f, name, now, rows[0]) for f, name, now, rows in _values(geom, names)
            if not any(_fits(now, row, length) for row in rows)]


def in_words(changed: list) -> str:
    f, name, now, was = changed[0]
    more = f", and {len(changed) - 1} more" if len(changed) > 1 else ""
    then, today = (", ".join(f"{x:g}" for x in row) for row in (was, [np.real(v.number) for v in now]))
    return f"{f.tag} was built with {name} = {then}, and the parameters now give {today} (SI units){more}"


def as_it_was(geom: Node, model: Node, names: Names, unit: str) -> tuple:
    """The geometry and the parameters that it was built with: those at the end of a sweep of the model, or
    else the numbers that stand next to the steps in place of their expressions."""
    for study in model.all("study").values():
        for sweep in study.all("feature").values():
            then = Names(names.texts, names.functions, names.attached, names.constants, names.plain)
            given = [sweep.get(k, []) for k in ("pname", "plistarr", "punit")]
            given = [v if isinstance(v, list) else [v] for v in given]
            try:
                for name, row, in_ in itertools.zip_longest(*given, fillvalue=""):
                    last, one = names.list(row)[-1], names(f"1[{in_ or 1}]")
                    then.set(name, last if any(last.dim) else Value(last.number * one.number, one.dim))
            except (ExpressionError, IndexError):
                continue
            if given[0] and not otherwise(geom, then.within(unit, "deg"), unit):
                return geom, then
    return _with_old_numbers(geom, names.within(unit, "deg"), unit), names


def _with_old_numbers(geom: Node, names: Names, unit: str) -> Node:
    out, length = copy.deepcopy(geom), names(f"1[{unit}]").number
    pairs = [(v, was) for _, _, now, rows in _values(out, names) for row in rows
             if _fits(now, row, length) for v, was in zip(now, row) if v.dim[0] and v.number]
    metres = sum(math.isclose(np.real(v.number), was, rel_tol=CLOSE) for v, was in pairs) * 2 >= len(pairs)
    for f, name, now, was in otherwise(out, names, unit):
        told = [f"{x!r}[{'m' if metres else unit}]" if v.dim[0] else f"{x!r}[deg]" if any(v.dim) else repr(x)
                for v, x in zip(now, was)]
        had = f.settings[name]
        f.settings[name] = _refilled(had, iter(told if isinstance(had, (dict, list)) else [" ".join(told)]))
    return out


def _parts(built, dimension: int) -> list:
    """Where the middle of every part is and how large it is, in the order of the numbers. The box around one
    does not serve: that around a free curve is only known to hold it."""
    rows, out = built.shape.of(dimension), []
    for one in built.numbers[dimension]:
        own = [rows[i] for i in np.atleast_1d(one)] if one is not None else []
        size = [r["measure"] for r in own]
        middle = np.average([r["center"] for r in own], axis=0, weights=size) if own else ()
        out.append([*middle, sum(size) ** (1 / dimension)] if own else None)
    return out


def _own(built):
    """A geometry as it was drawn, before one of two dimensions became one of three."""
    return built.plane.built if built.plane else built


def same_shape(drawn, saved) -> str:
    """What is different between the geometry that the steps gave and the one in the file, or nothing."""
    flat, drawn, saved = bool(saved.plane), _own(drawn), _own(saved)
    size = float(np.ptp(saved.shape.corners, axis=0).max())
    for dimension, name in ((2, "domains"), (1, "edges")) if flat else ((3, "domains"), (2, "faces")):
        a, b = _parts(drawn, dimension), _parts(saved, dimension)
        if len(a) != len(b):
            return f"they give {len(a)} {name}, and it has {len(b)}"
        for n, (x, y) in enumerate(zip(a, b), 1):
            if x and y and np.abs(np.subtract(x, y)).max() > CLOSE * size:
                return f"number {n} of its {name} is elsewhere or has another size"
    return ""


def _table(built) -> tuple:
    """Which parts bound every part, and which ones came from every object, all by number."""
    places = [{int(i): n for n, one in enumerate(built.numbers[d]) for i in np.atleast_1d(one)}
              for d in range(4)]
    bounds = [[sorted(places[d - 1][i] for i in built.shape.of(d)[int(k)][below]) for k in built.numbers[d]]
              for d, below in ((1, "corners"), (2, "edges"), (3, "faces"))]
    return bounds, {name: sorted((d, places[d][i]) for d, i in rows)
                    for of in (built.objects, built.used) for name, rows in of.items() if rows}


def counted_alike(then, now) -> bool:
    """Whether every part has the number that it had: it is bounded by the same ones, and came from the same
    object."""
    return _table(_own(then)) == _table(_own(now))
