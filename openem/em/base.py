# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What all simulation objects share: checked fields, comparison, copies, and a complete text.

A class lists its fields with :func:`entry`, which names the function that checks a value and
brings it into its stored form. Such a function takes the value and returns the stored one, or
raises ``ValueError`` with the end of a sentence that starts with the name of the field.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np

component = dataclasses.dataclass(frozen=True, kw_only=True, eq=False, repr=False)


def entry(convert, default=dataclasses.MISSING):
    """A field of a :class:`Component`, required unless it has a default."""
    return dataclasses.field(default=default, metadata={"convert": convert})


# --- the checks ------------------------------------------------------------------------------

def number(value) -> float:
    """Any number but nan; infinity is allowed. Minus zero becomes zero."""
    try:
        out = float(value) + 0.0
    except (TypeError, ValueError):
        raise ValueError(f"must be a number, not {value!r}") from None
    if math.isnan(out):
        raise ValueError("must be a number, not nan")
    return out


def finite(value) -> float:
    out = number(value)
    if math.isinf(out):
        raise ValueError("must be finite")
    return out


def positive(value) -> float:
    out = finite(value)
    if out <= 0:
        raise ValueError(f"must be larger than 0, not {out!r}")
    return out


def not_negative(value) -> float:
    out = number(value)
    if out < 0:
        raise ValueError(f"must not be negative, but is {out!r}")
    return out


def complex_number(value) -> complex:
    """A finite complex number, which may also be given as its real and imaginary part."""
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return complex(finite(value[0]), finite(value[1]))
    try:
        out = complex(value)
    except (TypeError, ValueError):
        raise ValueError(f"must be a complex number, not {value!r}") from None
    return complex(finite(out.real), finite(out.imag))


def integer(low: int):
    """An integer that is at least ``low``."""
    def convert(value) -> int:
        if isinstance(value, bool) or number(value) != int(value):
            raise ValueError(f"must be an integer, not {value!r}")
        if value < low:
            raise ValueError(f"must be at least {low}, not {value!r}")
        return int(value)
    return convert


def flag(value) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"must be True or False, not {value!r}")
    return bool(value)


def text(value) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"must be a text that is not empty, not {value!r}")
    return value


def one_of(*allowed):
    def convert(value):
        if value not in allowed:
            raise ValueError(f"must be one of {', '.join(map(repr, allowed))}, not {value!r}")
        return allowed[allowed.index(value)]
    return convert


def optional(convert):
    """None, or what ``convert`` takes."""
    return lambda value: None if value is None else convert(value)


def several(convert, count: int | None = None, least: int = 0):
    """A sequence of values, kept as a tuple: ``count`` of them, or at least ``least``."""
    def convert_all(value) -> tuple:
        if isinstance(value, (str, dict)) or not np.iterable(value):
            raise ValueError(f"must be a sequence, not {value!r}")
        out = tuple(convert(v) for v in value)
        if count is not None and len(out) != count:
            raise ValueError(f"must have {count} entries, not {len(out)}")
        if len(out) < least:
            raise ValueError(f"must have at least {least} entries, not {len(out)}")
        return out
    return convert_all


def instance(*names: str):
    """An object whose class, or a base class of it, has one of these names."""
    def convert(value):
        if not isinstance(value, Component) or not any(
                c.__name__ in names for c in type(value).__mro__):
            raise ValueError(f"must be a {' or '.join(names)} of openem.em, not "
                             f"{type(value).__name__}")
        return value
    return convert


def array(ndim: int):
    """An array of finite numbers with ``ndim`` axes, kept as a read-only copy."""
    def convert(value) -> np.ndarray:
        try:
            out = np.array(value, dtype=np.float64) + 0.0
        except (TypeError, ValueError):
            raise ValueError("must be an array of numbers") from None
        if out.ndim != ndim or not np.all(np.isfinite(out)):
            raise ValueError(f"must be an array of finite numbers with {ndim} axes")
        out.setflags(write=False)
        return out
    return convert


point = several(finite, 3)
extent = several(not_negative, 3)


# --- the base class --------------------------------------------------------------------------

_CLASSES: dict[str, type] = {}


def _labelled(value) -> bool:
    """Whether ``value`` is an ``xarray.DataArray``, asked without loading xarray."""
    return type(value).__name__ == "DataArray"


def _same(a, b) -> bool:
    if _labelled(a) or _labelled(b):
        return _labelled(a) and _labelled(b) and a.equals(b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    return a == b


def _hashable(value):
    """``value`` with the bytes of every array in its place."""
    if isinstance(value, tuple):
        return tuple(map(_hashable, value))
    return np.asarray(value).tobytes() if isinstance(value, np.ndarray) or _labelled(value) else value


def _plain(value):
    """``value`` in terms of what JSON knows."""
    if isinstance(value, Component):
        return value.to_dict()
    if isinstance(value, np.ndarray):
        return value.tolist() if not np.iscomplexobj(value) else {
            "real": value.real.tolist(), "imag": value.imag.tolist()}
    if _labelled(value):
        return {"type": "DataArray", "dims": list(value.dims), "values": _plain(value.values),
                "coords": {d: _plain(value.coords[d].values) for d in value.dims}}
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"{type(value).__name__} cannot be written as JSON")


def _objects(value):
    """The inverse of :func:`_plain`; lists become tuples or arrays when the object is made."""
    if isinstance(value, dict) and value.get("type") == "DataArray":
        import xarray as xr
        values = value["values"]
        if isinstance(values, dict):
            values = np.array(values["real"]) + 1j * np.array(values["imag"])
        return xr.DataArray(values, coords=value["coords"], dims=value["dims"])
    if isinstance(value, dict):
        return Component.from_dict(value)
    if isinstance(value, list):
        return [_objects(v) for v in value]
    return value


@component
class Component:
    """An object of a simulation.

    Two objects are equal when they have the same class and equal fields. ``attrs`` holds notes of
    the caller; they are part of the object, of its text and of the comparison.
    """

    attrs: dict = dataclasses.field(default_factory=dict)

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _CLASSES[cls.__name__] = cls

    def __post_init__(self):
        if not isinstance(self.attrs, dict):
            raise ValueError(f"{type(self).__name__}.attrs must be a dict")
        object.__setattr__(self, "attrs", dict(self.attrs))
        for f in dataclasses.fields(self):
            if "convert" in f.metadata:
                try:
                    value = f.metadata["convert"](getattr(self, f.name))
                except ValueError as err:
                    raise ValueError(f"{type(self).__name__}.{f.name} {err}") from None
                object.__setattr__(self, f.name, value)
        self._check()

    def _check(self) -> None:
        """Refuse fields that do not go together."""

    def _fields(self) -> dict:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def __eq__(self, other) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return self is other or _same(self._fields(), other._fields())

    def __hash__(self) -> int:
        return hash((type(self).__name__, *(
            _hashable(v) for k, v in self._fields().items() if k != "attrs")))

    def __repr__(self) -> str:
        """The class with the fields that differ from their defaults."""
        shown = []
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            default = {} if f.name == "attrs" else f.default
            if default is dataclasses.MISSING or not _same(value, default):
                value = value.tolist() if isinstance(value, np.ndarray) else value
                shown.append(f"{f.name}={value!r}")
        return f"{type(self).__name__}({', '.join(shown)})"

    def updated_copy(self, **changes):
        """The same object with some fields changed."""
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        """The class name under ``type``, and every field."""
        return {"type": type(self).__name__, **{k: _plain(v) for k, v in self._fields().items()}}

    @staticmethod
    def from_dict(data: dict):
        """The object :meth:`to_dict` was called on."""
        name = data.get("type")
        if name not in _CLASSES:
            raise ValueError(f"openem.em has no class {name!r}")
        return _CLASSES[name](**{k: v if k == "attrs" else _objects(v)
                                 for k, v in data.items() if k != "type"})

    def json(self) -> str:
        """All of the object as a text, the same for equal objects: usable as a key. Numbers are
        written so that reading them back gives the same bits."""
        return json.dumps(self.to_dict(), sort_keys=True)
