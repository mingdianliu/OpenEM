# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The arithmetic in project files of other programs: numbers with units, parameters, functions.

Two ways of writing a unit are understood: in brackets, as in ``w/2 + 3[mm]``, and attached to the
number, as in ``w/2 + 3mm``. The text is taken apart here and never handed to Python, so a project file
stays data, whatever it holds.

Every value carries its dimension next to its number, which is always in SI units: a width of ``3[mm]`` is
0.003 with the dimension of a length, while a plain ``3`` has none and means three of whatever unit the
place asks for. :meth:`Value.to` makes that choice.

    names = Names({"w": "3[mm]", "h": "w/2"})
    names("2*h + 1[mil]").to("mm")
"""

from __future__ import annotations

import cmath
import math
import re
from dataclasses import dataclass

#: The places of a dimension: length, mass, time, current, temperature, amount, light, angle
LENGTH = (1, 0, 0, 0, 0, 0, 0, 0)
NONE = (0,) * 8
ANGLE = (0,) * 7 + (1,)


class ExpressionError(ValueError):
    """A text that is not an expression, or one with an unknown name, function or unit."""


def _dim(length=0, mass=0, time=0, current=0, temperature=0, amount=0, light=0, angle=0) -> tuple:
    return (length, mass, time, current, temperature, amount, light, angle)


_BASE = {  # units that take a prefix
    "m": (1.0, LENGTH),
    "g": (1e-3, _dim(mass=1)),
    "s": (1.0, _dim(time=1)),
    "A": (1.0, _dim(current=1)),
    "K": (1.0, _dim(temperature=1)),
    "mol": (1.0, _dim(amount=1)),
    "cd": (1.0, _dim(light=1)),
    "Hz": (1.0, _dim(time=-1)),
    "N": (1.0, _dim(1, 1, -2)),
    "Pa": (1.0, _dim(-1, 1, -2)),
    "J": (1.0, _dim(2, 1, -2)),
    "W": (1.0, _dim(2, 1, -3)),
    "V": (1.0, _dim(2, 1, -3, -1)),
    "ohm": (1.0, _dim(2, 1, -3, -2)),
    "S": (1.0, _dim(-2, -1, 3, 2)),
    "F": (1.0, _dim(-2, -1, 4, 2)),
    "H": (1.0, _dim(2, 1, -2, -2)),
    "C": (1.0, _dim(0, 0, 1, 1)),
    "Wb": (1.0, _dim(2, 1, -2, -1)),
    "T": (1.0, _dim(0, 1, -2, -1)),
    "rad": (1.0, ANGLE),
    "eV": (1.602176634e-19, _dim(2, 1, -2)),
    "L": (1e-3, _dim(3)),
    "l": (1e-3, _dim(3)),
    "bar": (1e5, _dim(-1, 1, -2)),
    "G": (1e-4, _dim(0, 1, -2, -1)),
    "Oe": (1e3 / (4 * math.pi), _dim(-1, 0, 0, 1)),
    "cal": (4.184, _dim(2, 1, -2)),
    "mho": (1.0, _dim(-2, -1, 3, 2)),
}
_PREFIX = {"Y": 1e24, "Z": 1e21, "E": 1e18, "P": 1e15, "T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "h": 1e2,
           "da": 1e1, "d": 1e-1, "c": 1e-2, "m": 1e-3, "u": 1e-6, "\u00b5": 1e-6, "\u03bc": 1e-6, "n": 1e-9,
           "p": 1e-12, "f": 1e-15, "a": 1e-18, "z": 1e-21, "y": 1e-24}
_WHOLE = {                                                   # units that take none
    "deg": (math.pi / 180, ANGLE), "degree": (math.pi / 180, ANGLE), "\u00b0": (math.pi / 180, ANGLE),
    "in": (0.0254, LENGTH), "inch": (0.0254, LENGTH), "ft": (0.3048, LENGTH), "mil": (25.4e-6, LENGTH),
    "uin": (25.4e-9, LENGTH), "yd": (0.9144, LENGTH), "mi": (1609.344, LENGTH), "mile": (1609.344, LENGTH),
    "ang": (1e-10, LENGTH), "angstrom": (1e-10, LENGTH), "micron": (1e-6, LENGTH), "meter": (1.0, LENGTH),
    "min": (60.0, _dim(time=1)), "h": (3600.0, _dim(time=1)), "hour": (3600.0, _dim(time=1)),
    "d": (86400.0, _dim(time=1)), "day": (86400.0, _dim(time=1)), "a": (31557600.0, _dim(time=1)),
    "rpm": (math.pi / 30, _dim(time=-1)), "atm": (101325.0, _dim(-1, 1, -2)),
    "psi": (6894.757293168, _dim(-1, 1, -2)), "lb": (0.45359237, _dim(mass=1)),
    "lbm": (0.45359237, _dim(mass=1)), "lbf": (4.4482216152605, _dim(1, 1, -2)),
    "H/m": (1.0, _dim(1, 1, -2, -2)), "%": (0.01, NONE), "1": (1.0, NONE), "": (1.0, NONE),
    "percent": (0.01, NONE), "ppm": (1e-6, NONE), "D": (3.33564095198152e-30, _dim(1, 0, 1, 1)),
}
#: Temperatures that do not count from absolute zero: the factor and what is added.
_OFFSET = {
    "degC": (1.0, 273.15),
    "cel": (1.0, 273.15),
    "degF": (5 / 9, 459.67 * 5 / 9),
    "fah": (5 / 9, 459.67 * 5 / 9),
}


def _one_unit(name: str) -> tuple:
    for table in (_WHOLE, _BASE):
        if name in table:
            return table[name]
    for n in (1, 2):
        if name[:n] in _PREFIX and name[n:] in _BASE:
            factor, dim = _BASE[name[n:]]
            return _PREFIX[name[:n]] * factor, dim
    if name in _OFFSET:                                      # as part of a unit: a difference
        return _OFFSET[name][0], _dim(temperature=1)
    raise ExpressionError(f"unknown unit {name!r}")


def unit(text: str) -> tuple:
    """``(factor, dimension)`` of a unit such as ``mm``, ``S/m``, ``kg/m^3`` or ``J/(kg*K)``."""
    text = text.strip()
    if text in _WHOLE:
        return _WHOLE[text]
    words = re.findall(r"[A-Za-z%\u00b0\u00b5\u03bc]+|[\d.]+|[-+*/^()]|\S", text)
    at = 0

    def product():
        nonlocal at
        factor, dim = power()
        while at < len(words) and words[at] in ("*", "/"):
            sign = 1 if words[at] == "*" else -1
            at += 1
            f, d = power()
            factor, dim = factor * f**sign, tuple(a + sign * b for a, b in zip(dim, d))
        return factor, dim

    def power():
        nonlocal at
        if at >= len(words):
            raise ExpressionError(f"the unit [{text}] ends too early")
        word = words[at]
        at += 1
        if word == "(":
            out = product()
            if at >= len(words) or words[at] != ")":
                raise ExpressionError(f"a bracket is left open in the unit [{text}]")
            at += 1
        elif re.fullmatch(r"\d+\.?\d*|\.\d+", word):
            out = float(word), NONE
        else:
            out = _one_unit(word)
        if at < len(words) and words[at] == "^":
            m = re.match(r"\^(?:([-+]?[\d.]+)|\(([-+]?[\d.]+)\))", "".join(words[at:]))
            if not m:
                raise ExpressionError(f"the unit [{text}] lacks a power after ^")
            length = 0
            while length < m.end():
                length += len(words[at])
                at += 1
            n = float(m.group(1) or m.group(2))
            out = out[0]**n, tuple(a * n for a in out[1])
        return out

    out = product()
    if at != len(words):
        raise ExpressionError(f"the unit [{text}] cannot be read at {words[at]!r}")
    return out


@dataclass(frozen=True)
class Value:
    """A number in SI units with its dimension."""
    number: complex
    dim: tuple = NONE

    def to(self, name: str) -> float:
        """The number in this unit. A value without a dimension is taken to be in it already."""
        factor, dim = unit(name)
        plain = self.dim == NONE
        if not plain and self.dim[:7] != dim[:7]:
            raise ExpressionError(f"a value of dimension {show(self.dim)} where {name!r} is asked for")
        if not plain and self.dim != dim and dim[7]:
            plain = True                                     # a ratio where an angle is asked for
        number = self.number if plain else self.number / factor
        if isinstance(number, complex):
            if abs(number.imag) > 1e-12 * abs(number):
                raise ExpressionError(f"a complex value ({number:g}) where a real one is asked for")
            number = number.real
        return float(number)


def show(dim) -> str:
    """A dimension in words, for messages."""
    names = ("m", "kg", "s", "A", "K", "mol", "cd", "rad")
    return "*".join(n if p == 1 else f"{n}^{p:g}" for n, p in zip(names, dim) if p) or "1"


CONSTANTS = {
    "pi": Value(math.pi),
    "e": Value(math.e),
    "i": Value(1j),
    "j": Value(1j),
    "inf": Value(math.inf),
    "c_const": Value(299792458.0, _dim(1, 0, -1)),
    "c0": Value(299792458.0, _dim(1, 0, -1)),
    "epsilon0_const": Value(8.8541878128e-12, _dim(-3, -1, 4, 2)),
    "eps0": Value(8.8541878128e-12, _dim(-3, -1, 4, 2)),
    "mu0_const": Value(1.25663706212e-6, _dim(1, 1, -2, -2)),
    "u0": Value(1.25663706212e-6, _dim(1, 1, -2, -2)),
    "Z0_const": Value(376.730313668, _dim(2, 1, -3, -2)),
    "h_const": Value(6.62607015e-34, _dim(2, 1, -1)),
    "hbar_const": Value(1.054571817e-34, _dim(2, 1, -1)),
    "e_const": Value(1.602176634e-19, _dim(0, 0, 1, 1)),
    "me_const": Value(9.1093837015e-31, _dim(mass=1)),
    "k_B_const": Value(1.380649e-23, _dim(2, 1, -2, 0, -1)),
    "R_const": Value(8.31446261815324, _dim(2, 1, -2, 0, -1, -1)),
    "N_A_const": Value(6.02214076e23, _dim(amount=-1)),
    "F_const": Value(96485.33212, _dim(0, 0, 1, 1, 0, -1)),
    "sigma_const": Value(5.670374419e-8, _dim(0, 1, -3, 0, -4)),
    "g_const": Value(9.80665, _dim(1, 0, -2)),
}


def _plain(v: Value, what: str):
    if v.dim[:7] != NONE[:7]:
        raise ExpressionError(f"{what} of a value of dimension {show(v.dim)}")
    return v.number


def _of_ratio(name):
    """A function of a ratio or an angle that gives a ratio."""
    def call(v):
        x = _plain(v, name)
        if isinstance(x, complex):
            return Value(getattr(cmath, name)(x))
        try:
            return Value(getattr(math, name)(x))
        except ValueError:                                   # sqrt and log below zero, asin above one
            return Value(getattr(cmath, name)(x))
    return call


def _sqrt(v):
    x = v.number
    root = cmath.sqrt(x) if isinstance(x, complex) or x < 0 else math.sqrt(x)
    return Value(root, tuple(d / 2 for d in v.dim))


def _same(values, what):
    dim = next((v.dim for v in values if v.number != 0 and v.dim != NONE), NONE)
    if any(v.dim[:7] != dim[:7] for v in values if v.number != 0):
        raise ExpressionError(f"{what} of values of different dimensions")
    return dim


def _atan2(y, x):
    _same((y, x), "atan2")
    return Value(math.atan2(y.number, x.number))


def _mod(a, b):
    _same((a, b), "mod")
    return Value(a.number - b.number * math.floor(a.number / b.number), a.dim)


def _bounds(which, name):
    return lambda *v: Value(which(x.number for x in v), _same(v, name))


def _round(x):
    return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)


FUNCTIONS = {name: _of_ratio(name) for name in (
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "exp",
    "log", "log10")}
FUNCTIONS.update(
    {
        "ln": _of_ratio("log"),
        "log2": lambda v: Value(math.log2(_plain(v, "log2"))),
        "sqrt": _sqrt,
        "atan2": _atan2,
        "abs": lambda v: Value(abs(v.number), v.dim),
        "sign": lambda v: Value(float((v.number > 0) - (v.number < 0))),
        "sgn": lambda v: Value(float((v.number > 0) - (v.number < 0))),
        "floor": lambda v: Value(float(math.floor(v.number + 1e-12 * abs(v.number))), v.dim),
        "ceil": lambda v: Value(float(math.ceil(v.number - 1e-12 * abs(v.number))), v.dim),
        "round": lambda v: Value(float(_round(v.number)), v.dim),
        "int": lambda v: Value(float(int(v.number)), v.dim),
        "nint": lambda v: Value(float(_round(v.number)), v.dim),
        "mod": _mod,
        "rem": _mod,
        "min": _bounds(min, "min"),
        "max": _bounds(max, "max"),
        "real": lambda v: Value(complex(v.number).real, v.dim),
        "imag": lambda v: Value(complex(v.number).imag, v.dim),
        "re": lambda v: Value(complex(v.number).real, v.dim),
        "im": lambda v: Value(complex(v.number).imag, v.dim),
        "conj": lambda v: Value(complex(v.number).conjugate(), v.dim),
        "arg": lambda v: Value(cmath.phase(v.number)),
        "pow": lambda a, b: _power(a, b),
    }
)


def _power(a: Value, b: Value) -> Value:
    n = _plain(b, "a power")
    if a.dim != NONE and (isinstance(n, complex) and n.imag):
        raise ExpressionError("a complex power of a value with a dimension")
    try:
        number = a.number**n
    except ZeroDivisionError:
        raise ExpressionError("a division by zero") from None
    return Value(number, tuple(d * complex(n).real for d in a.dim) if a.dim != NONE else NONE)


#: So many values at most in a range.
LONGEST = 1_000_000

_TOKEN = re.compile(r"""\s*(?:
    (?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)
  | (?P<unit>\[[^\]]*\])
  | (?P<name>[A-Za-z_$\u0370-\u03ff][\w$\u0370-\u03ff]*(?:\.[A-Za-z_]\w*)*)
  | (?P<sign>&&|\|\||==|!=|<=|>=|[-+*/^(),<>!])
  )""", re.VERBOSE)


def _tokens(text: str) -> list:
    out, at = [], 0
    text = text.strip()
    while at < len(text):
        m = _TOKEN.match(text, at)
        if not m:
            raise ExpressionError(f"cannot read {text!r} at {text[at:at + 12]!r}")
        out.append((m.lastgroup, m.group(m.lastgroup), m.start(m.lastgroup)))
        at = m.end()
    return out


class _Parser:
    """One expression, from left to right, with the usual order of the operators."""
    LEVELS = (("||",), ("&&",), ("==", "!="), ("<", ">", "<=", ">="), ("+", "-"), ("*", "/"))

    def __init__(self, text, names, attached):
        self.text, self.names, self.attached = text, names, attached
        self.tokens, self.at = _tokens(text), 0

    def sign(self, *which):
        if (
            self.at < len(self.tokens)
            and self.tokens[self.at][0] == "sign"
            and self.tokens[self.at][1] in which
        ):
            self.at += 1
            return self.tokens[self.at - 1][1]
        return None

    def need(self, which):
        if not self.sign(which):
            raise ExpressionError(f"{self.text!r} lacks a {which!r}")

    def whole(self) -> Value:
        if not self.tokens:
            raise ExpressionError("an empty expression")
        out = self.level(0)
        if self.at != len(self.tokens):
            raise ExpressionError(f"cannot read {self.text!r} at {self.tokens[self.at][1]!r}")
        return out

    def level(self, n) -> Value:
        if n == len(self.LEVELS):
            return self.unary()
        left = self.level(n + 1)
        while op := self.sign(*self.LEVELS[n]):
            left = self.apply(op, left, self.level(n + 1))
        return left

    def unary(self) -> Value:
        op = self.sign("-", "+", "!")
        if not op:
            return self.power()
        v = self.unary()
        return v if op == "+" else Value(-v.number, v.dim) if op == "-" else Value(float(not v.number))

    def power(self) -> Value:
        base = self.with_unit()
        if self.sign("^"):
            op = self.sign("-", "+")
            n = self.with_unit()
            if self.sign("^"):
                raise ExpressionError(
                    f"{self.text!r} has one power on another: put brackets around the first or the second"
                )
            return _power(base, Value(-n.number, n.dim) if op == "-" else n)
        return base

    def with_unit(self) -> Value:
        v = self.atom()
        while self.at < len(self.tokens) and self.tokens[self.at][0] == "unit":
            name = self.tokens[self.at][1][1:-1].strip()
            self.at += 1
            v = self.scaled(v, name)
        return Value(v.number) if self.names.bare else v

    def scaled(self, v, name):
        if name in _OFFSET and v.dim == NONE:
            factor, offset = _OFFSET[name]
            return Value(v.number * factor + offset, _dim(temperature=1))
        factor, dim = unit(name)
        return Value(v.number * factor, tuple(a + b for a, b in zip(v.dim, dim)))

    def atom(self) -> Value:
        if self.at >= len(self.tokens):
            raise ExpressionError(f"{self.text!r} ends too early")
        kind, word, place = self.tokens[self.at]
        self.at += 1
        if kind == "number":
            v = Value(float(word))
            if self.at < len(self.tokens):                   # what follows without a space: 2.5j, or 3mm
                kind, name, start = self.tokens[self.at]
                if kind == "name" and start == place + len(word) and (self.attached or name in ("i", "j")):
                    self.at += 1
                    return Value(v.number * 1j) if name in ("i", "j") else self.scaled(v, name)
            return v
        if kind == "name":
            if self.sign("("):
                return self.call(word)
            return self.names.value(word)
        if word == "(":
            v = self.level(0)
            self.need(")")
            return v
        raise ExpressionError(f"cannot read {self.text!r} at {word!r}")

    def call(self, name) -> Value:
        if name == "if":                                     # only the branch that holds is worked out
            start = self.at
            values = self.arguments(lazy=True)
            if len(values) != 3:
                raise ExpressionError(f"if() takes three arguments, in {self.text!r}")
            end, self.at = self.at, start
            which = self.level(0).number
            self.at = values[1 if which else 2]
            out, self.at = self.level(0), end
            return out
        if name == "integrate" and name not in self.names.functions:
            start, places = self.at, self.arguments(lazy=True)
            ends = [*(p - 1 for p in places[1:]), self.at - 1]
            return self.integral([" ".join(word for _, word, _ in self.tokens[a:b])
                                  for a, b in zip(places, ends)] if start < self.at else [])
        args = self.arguments()
        function = self.names.functions.get(name) or FUNCTIONS.get(name)
        if function is None:
            raise ExpressionError(f"unknown function {name}() in {self.text!r}")
        try:
            return function(*args)
        except TypeError:
            raise ExpressionError(f"{name}() does not take {len(args)} arguments like those in "
                                  f"{self.text!r}") from None
        except (ValueError, OverflowError, ZeroDivisionError) as e:
            if isinstance(e, ExpressionError):
                raise
            raise ExpressionError(f"{name}() in {self.text!r}: {e}") from None

    def integral(self, parts: list) -> Value:
        """``integrate(expression, variable, start, end)``, and perhaps a tolerance, which is not needed: each
        decade of the distance from the start is worked out by itself."""
        from scipy.integrate import quad
        if len(parts) not in (4, 5):
            raise ExpressionError(f"integrate() takes an expression, a variable, a start and an end, in "
                                  f"{self.text!r}")
        text, variable, *ends = parts[:4]
        a, b = (self.names(t) for t in ends)
        along, units = _same((a, b), "integrate()"), []
        if any(isinstance(v.number, complex) or math.isinf(v.number) for v in (a, b)):
            raise ExpressionError(f"an integral between ends that are not real numbers, in {self.text!r}")

        def at(x: float) -> complex:
            v = self.names.within(**{variable: Value(x, along)})(text)
            units.append(v)
            return complex(v.number)

        cuts = [a.number, *(a.number + (b.number - a.number) * 10.0**k for k in range(-15, 1))]
        total = sum(quad(part, low, high, limit=200, epsrel=1e-8)[0] * way
                    for low, high in zip(cuts, cuts[1:])
                    for part, way in ((lambda x: at(x).real, 1), (lambda x: at(x).imag, 1j)))
        dim = _same(units, "integrate()")
        return Value(total if total.imag else total.real, tuple(p + q for p, q in zip(dim, along)))

    def arguments(self, lazy=False) -> list:
        """The arguments up to the closing bracket; with ``lazy`` only the place where each begins."""
        out = []
        if self.sign(")"):
            return out
        while True:
            if lazy:
                out.append(self.at)
                deep = 0
                while self.at < len(self.tokens):
                    word = self.tokens[self.at][1]
                    if not deep and word in (",", ")"):
                        break
                    deep += (word == "(") - (word == ")")
                    self.at += 1
            else:
                out.append(self.level(0))
            if self.sign(")"):
                return out
            self.need(",")

    def apply(self, op, a, b) -> Value:
        x, y = a.number, b.number
        if op == "*":
            return Value(x * y, tuple(p + q for p, q in zip(a.dim, b.dim)))
        if op == "/":
            if y == 0:
                raise ExpressionError(f"a division by zero in {self.text!r}")
            return Value(x / y, tuple(p - q for p, q in zip(a.dim, b.dim)))
        if op in ("&&", "||"):
            return Value(float(bool(x) and bool(y) if op == "&&" else bool(x) or bool(y)))
        if a.dim != b.dim and x != 0 and y != 0:  # "25/2 - w/2" in a drawing in millimetres
            plain = (
                self.names.plain.get(b.dim if a.dim == NONE else a.dim) if NONE in (a.dim, b.dim) else None
            )
            if plain is not None:
                a, b = (Value(x * plain, b.dim), b) if a.dim == NONE else (a, Value(y * plain, a.dim))
                x, y = a.number, b.number
        if a.dim[:7] != b.dim[:7] and x != 0 and y != 0:
            raise ExpressionError(f"{self.text!r} puts a value of dimension {show(a.dim)} and one of "
                                  f"{show(b.dim)} together with {op!r}")
        if op in "+-":
            dim = a.dim if a.dim != NONE and (x != 0 or b.dim == NONE) else b.dim
            return Value(x + y if op == "+" else x - y, dim)
        near = abs(x - y) <= 1e-12 * max(abs(x), abs(y))
        return Value(float({"==": near, "!=": not near, "<": x < y and not near, ">": x > y and not near,
                            "<=": x < y or near, ">=": x > y or near}[op]))


class _Outer:
    """Names that are looked up in another set of them."""

    def __init__(self, names):
        self.names = names

    def __contains__(self, name) -> bool:
        return name in self.names.texts or name in self.names.constants

    def __getitem__(self, name) -> Value:
        return self.names.value(name)


class Names:
    """The parameters and functions of a project, each worked out when it is first asked for.

    ``attached``: units stand next to their number without brackets. ``plain``: what a number without a unit
    means when a value with this dimension is added to it, as ``{dimension: factor}`` (:meth:`within`).
    ``bare``: every value is its number in SI units, as in the rule of a function between numbers."""

    def __init__(self, texts=(), functions=None, attached=False, constants=CONSTANTS, plain=None, bare=False):
        self.texts, self.plain = dict(texts), dict(plain or {})
        self.functions = dict(functions or {})
        self.attached, self.constants, self.bare = attached, constants, bare
        self._known, self._open = {}, []

    def within(self, *units, **more) -> Names:
        """The same names where plain numbers are in these units, such as a drawing in ``mm`` and ``deg``. The
        parameters keep the values they have outside. ``more``: names that are added, as texts."""
        plain = {dim: factor for factor, dim in map(unit, units)}
        return Names(more, self.functions, self.attached, _Outer(self), plain or self.plain, self.bare)

    def set(self, name: str, text) -> None:
        self.texts[name] = text
        self._known.clear()

    def remove(self, name: str) -> None:
        self.texts.pop(name, None)
        self._known.clear()

    def value(self, name: str) -> Value:
        if name in self._known:
            return self._known[name]
        if name not in self.texts:
            if name in self.constants:
                return self.constants[name]
            raise ExpressionError(f"unknown name {name!r}")
        if name in self._open:
            raise ExpressionError(
                "the parameters " + " -> ".join([*self._open, name]) + " refer to each other"
            )
        self._open.append(name)
        try:
            out = self._known[name] = self(self.texts[name])
        except ExpressionError as e:
            raise ExpressionError(str(e) if str(e).startswith("parameter") or "refer to each" in str(e)
                                  else f"parameter {name!r}: {e}") from None
        finally:
            self._open.pop()
        return out

    def __call__(self, text) -> Value:
        """The value of an expression (a text, or a number as it is)."""
        if isinstance(text, Value):
            return text
        if isinstance(text, bool) or isinstance(text, (int, float)):
            return Value(float(text))
        try:
            return _Parser(str(text), self, self.attached).whole()
        except OverflowError:
            raise ExpressionError(f"{str(text)[:80]!r} is too large") from None
        except RecursionError:
            raise ExpressionError(f"{str(text)[:80]!r} is nested too deep") from None

    def list(self, text) -> list:
        """The values of a list: entries set apart by commas or spaces. An entry may hold one
        ``range(start, step, end)``, which stands for each of its values in turn: ``a*range(0, 1, 3)``, or
        ``10^{range(0, 1, 3)}``."""
        if not isinstance(text, str):
            return [self(t) for t in text] if isinstance(text, (list, tuple)) else [self(text)]
        out = []
        for part in _split(re.sub(r"\{([^{}]*)\}", r"(\1)", text)):
            m = re.search(r"\brange\s*\(", part)
            if not m:
                out.append(self(part))
                continue
            close = _closing(part, m.end())
            inner = [self(p) for p in _split(part[m.end():close], ",")]
            if len(inner) == 2:
                inner = [inner[0], Value(1.0, NONE), inner[1]]
            if len(inner) != 3:
                raise ExpressionError(f"range() takes a start, a step and an end, in {text!r}")
            start, step, end = inner
            dim = _same(inner, "range()")
            if step.number == 0 or (end.number - start.number) / step.number < -1e-9:
                raise ExpressionError(f"{part.strip()!r} never reaches its end")
            n = int(math.floor((end.number - start.number) / step.number + 1e-9))
            if n >= LONGEST:
                raise ExpressionError(f"{part.strip()!r} has more than {LONGEST} values")
            rest = part[:m.start()], part[close + 1:]
            for k in range(n + 1):
                value = Value(start.number + k * step.number, dim)
                out.append(self.within(one_of_range=value)("one_of_range".join(rest))
                           if "".join(rest).strip() else value)
        return out


def _closing(text: str, at: int) -> int:
    """Where the bracket closes that was opened just before ``at``."""
    deep = 1
    for i in range(at, len(text)):
        deep += (text[i] == "(") - (text[i] == ")")
        if not deep:
            return i
    raise ExpressionError(f"a bracket of {text.strip()!r} does not close")


def _split(text: str, at: str = ", \t\n") -> list:
    """The parts of a list, set apart outside brackets. A space next to an operator sets nothing apart."""
    parts, deep, part = [], 0, ""
    if " " in at:
        text = (
            re.sub(r"\s*([-+*/^])\s+", r"\1", text.strip()) if re.search(r"[*/^]\s|\s[-+]\s", text) else text
        )
    for ch in text:
        deep += (ch in "([") - (ch in ")]")
        if ch in at and deep == 0:
            parts.append(part)
            part = ""
        else:
            part += ch
    parts.append(part)
    return [p for p in parts if p.strip()]
