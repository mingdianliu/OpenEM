# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What a script draws with PyEDB, a printed circuit board in layers, until HFSS takes it as a component.

Plain numbers of a layout are metres. Its lowest layer begins at z = 0. Layers of metal on the two outer
sides of the board become sheets where they meet it, with their thickness in the loss: a grid would need cells
as thin as the foil to hold it as a body. Layers of metal within the board stay bodies."""

from __future__ import annotations

from .expressions import ExpressionError, Names
from .hfss_design import Condition, Place
from .script import Call, ScriptError, Thing, Unknown, _wild


def metres(v) -> float:
    """A length of a layout: a number in metres, or a text with its unit."""
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ScriptError(f"{v!r} is no length")
    try:
        out = Names(attached=True)(v)
        return float(out.to("m") if any(out.dim) else out.to("1"))
    except ExpressionError as e:
        raise ScriptError(str(e)) from None


class Layout(Thing):
    """``Edb(...)``."""
    IDLE = ("save", "save_edb", "close", "close_edb", "nets", "logger")

    def __init__(self):
        self.materials, self.layers, self.shapes, self.ports = {}, [], [], []
        self.parts = {"materials": _Part(self, _Materials), "stackup": _Part(self, _Stackup),
                      "modeler": _Part(self, _Shapes), "excitation_manager": _Part(self, _Terminals)}

    def get(self, s, name):
        if name in self.parts:
            return self.parts[name]
        return Unknown(f"{name} of the layout", idle=True) if name in self.IDLE else super().get(s, name)

    def _levels(self) -> list:
        """``(layer, lower face, upper face)`` from the lowest layer to the highest."""
        out, z = [], 0.0
        for layer in self.layers[::-1]:
            out.append((layer, z, z + layer["thickness"]))
            z += layer["thickness"]
        return out

    def draw(self, s) -> None:
        """Put the layout into the design of the script ``s``."""
        levels, text = self._levels(), lambda v: f"{round(v, 15)!r}m"
        boards = [n for n, (layer, *_) in enumerate(levels) if layer["type"] == "dielectric"]
        metals = [n for n, (layer, *_) in enumerate(levels) if layer["type"] == "signal"]
        if not boards or not self.shapes:
            raise ScriptError("a layout without a layer of dielectric, or without a shape of metal")
        s.design.materials.update(self.materials)
        faces = {}                                           # where the conductor of a layer meets the board
        for n in metals:
            layer, low, high = levels[n]
            flat = n > boards[-1] or n < boards[0]
            faces[layer["name"]] = (low if n > boards[-1] else high,) if flat else (low, high)
            for points in (p for name, p in self.shapes if name == layer["name"]):
                z = faces[layer["name"]][0]
                outline = [[text(x), text(y), text(z)] for x, y in points]
                body = s.drawn("polygon", s.new(None, layer["name"]), None if flat else layer["material"],
                               points=outline)
                if flat:
                    s.design.conditions.append(Condition(
                        "finite conductivity", body.name, [Place(body.name)],
                        {"material": layer["material"], "thickness": text(high - low)}, s.line))
                else:
                    s.step("extrude", body.name, by=["0m", "0m", text(high - low)])
        every = [p for _, points in self.shapes for p in points]
        low, high = ([f(p[a] for p in every) for a in (0, 1)] for f in (min, max))
        for n in boards:
            layer, z, top = levels[n]
            s.drawn("box", s.new(None, layer["name"]), layer["material"], origin=[text(v) for v in (*low, z)],
                    size=[text(v) for v in (high[0] - low[0], high[1] - low[1], top - z)])
        for name, ends, impedance in self.ports:
            line = []
            for x, y, layer in ends:
                other = next(e[2] for e in ends if e[2] != layer)
                z = faces[layer]
                line.append([text(x), text(y), text(min(z, key=lambda v: abs(v - faces[other][0])))])
            s.design.conditions.append(Condition("lumped port", name, [],
                                                 {"impedance": impedance, "line": line}, s.line))
        s.report.changed(s.line, "the boards end where the outermost metal ends, as the script does not say "
                         "how far they reach; outer layers of metal are sheets that keep their thickness "
                         "in the loss; there is air between the traces of a layer")


class _Part(Thing):
    """A part of a layout, with the calls of ``of``."""

    def __init__(self, layout: Layout, of: type):
        self.layout, self.of = layout, of

    def get(self, s, name):
        do = getattr(self.of, "do_" + name, None)
        return Call(lambda s, a, k: do(self.layout, s, a, k)) if do else Unknown(
            f"{name} of a layout is not known")


class _Materials:
    def do_add_conductor_material(self, s, a, k):
        v = s.bind(a, k, "name conductivity")
        self.materials[v["name"]] = {"conductivity": v["conductivity"]}

    def do_add_dielectric_material(self, s, a, k):
        v = s.bind(a, k, "name permittivity dielectric_loss_tangent")
        self.materials[v["name"]] = {"permittivity": v["permittivity"],
                                     "loss_tangent": v["dielectric_loss_tangent"]}


class _Stackup:
    WORDS = "name layer_type? material? thickness?"

    def _put(self, s, v, at: int) -> None:
        kind = v["layer_type"] or "signal"
        if kind not in ("signal", "dielectric"):
            raise ScriptError(f"a layer of the type {kind}")
        if v["material"] is None or v["thickness"] is None:
            raise ScriptError("a layer whose material and thickness the script does not say")
        if v["name"] in (layer["name"] for layer in self.layers):
            raise ScriptError(f"a second layer {v['name']!r}")
        self.layers.insert(at, {"name": v["name"], "type": kind, "material": v["material"],
                                "thickness": metres(v["thickness"])})

    def _beside(self, name) -> int:
        at = [n for n, layer in enumerate(self.layers) if layer["name"] == name]
        if not at:
            raise ScriptError(f"there is no layer {name!r}")
        return at[0]

    def do_add_layer_top(self, s, a, k):
        _Stackup._put(self, s, s.bind(a, k, _Stackup.WORDS), 0)

    def do_add_layer_bottom(self, s, a, k):
        _Stackup._put(self, s, s.bind(a, k, _Stackup.WORDS), len(self.layers))

    def do_add_layer_below(self, s, a, k):
        v = s.bind(a, k, _Stackup.WORDS.replace("name", "name base_layer_name", 1))
        _Stackup._put(self, s, v, _Stackup._beside(self, v["base_layer_name"]) + 1)

    def do_add_layer_above(self, s, a, k):
        v = s.bind(a, k, _Stackup.WORDS.replace("name", "name base_layer_name", 1))
        _Stackup._put(self, s, v, _Stackup._beside(self, v["base_layer_name"]))


class _Shapes:
    def _add(self, layer, points) -> None:
        kind = next((x["type"] for x in self.layers if x["name"] == layer), None)
        if kind != "signal":
            raise ScriptError(f"there is no layer of metal {layer!r}")
        self.shapes.append((layer, points))

    def do_create_polygon(self, s, a, k):
        v = s.bind(a, k, "points layer_name net_name?")
        if not isinstance(v["points"], (list, tuple)) or len(v["points"]) < 3 or not all(
                isinstance(p, (list, tuple)) and len(p) == 2 for p in v["points"]):
            raise ScriptError("an outline with other parts than straight lines")
        _Shapes._add(self, v["layer_name"], [tuple(map(metres, p)) for p in v["points"]])

    def do_create_rectangle(self, s, a, k):
        v = s.bind(a, k, "layer_name net_name? lower_left_point upper_right_point")
        (x0, y0), (x1, y1) = (map(metres, v[n]) for n in ("lower_left_point", "upper_right_point"))
        _Shapes._add(self, v["layer_name"], [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


class _Terminals:
    def do_create_point_terminal(self, s, a, k):
        v = s.bind(a, k, "x y layer net name?")
        if v["layer"] not in (x["name"] for x in self.layers if x["type"] == "signal"):
            raise ScriptError(f"there is no layer of metal {v['layer']!r}")
        return _Terminal(self, v["name"], (metres(v["x"]), metres(v["y"]), v["layer"]))


class _Terminal(Thing):
    """One end of a port: a point on a layer. It becomes a port with the other end, its reference."""

    def __init__(self, layout, name, at):
        self.layout, self.name, self.at = layout, name, at

    def set(self, s, name, v):
        if name != "reference_terminal":
            super().set(s, name, v)
        if u := _wild(v):
            raise ScriptError(f"{name} is not known: {u.why}")
        if not isinstance(v, _Terminal) or v.at[2] == self.at[2]:
            raise ScriptError("a reference that is no point on another layer")
        name = self.name or f"Port{len(self.layout.ports) + 1}"
        self.layout.ports.append((name, (v.at, self.at), 50))
