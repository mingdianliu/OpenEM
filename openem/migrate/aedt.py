# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""HFSS projects (``.aedt``) as the records of an HFSS design.

A project is a text of nested blocks, ``$begin 'name'`` to ``$end 'name'``, with lines ``key=value`` and
``key(value, value)`` in them. :func:`blocks` reads the text, and the rest of this file looks up what the
records of :mod:`openem.migrate.hfss_design` need. The settings have the names of the scripting interface of
the program. Only what is known by its name is taken over: any other operation, boundary condition or setting
of one is reported as not supported, with its line, and blocks that are not looked at are named in a remark.

This reader was written without a project saved by the program at hand: it has only read those that its tests
write. Not taken over, although many projects have them: bodies that are united, subtracted or copied,
coordinate systems of their own, 3D components, and a condition on some of the faces of a solid, because the
file numbers the faces and does not say where they lie."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .hfss_design import Condition, Design, Place, Setup, Step
from .report import Report


class AedtError(ValueError):
    """A project that cannot be read."""


class _Refused(Exception):
    """A part of a project that cannot be taken over."""


# -- the text

@dataclass
class Block:
    """A block: its settings, its lines ``key(a, b)`` as ``(key, [a, b])``, and the blocks in it. ``odd``
    holds the lines that are none of these."""
    name: str
    line: int
    values: dict = field(default_factory=dict)
    lists: list = field(default_factory=list)
    inner: list = field(default_factory=list)
    odd: list = field(default_factory=list)

    def all(self, name: str) -> list:
        return [b for b in self.inner if b.name == name]

    def at(self, *names) -> Block:
        """The block down a path, an empty one where there is none."""
        here = self
        for n in names:
            here = next(iter(here.all(n)), None) or Block(n, here.line)
        return here

    def below(self) -> list:
        """All blocks in this one, at any depth."""
        return [b for i in self.inner for b in (i, *i.below())]

    def find(self, key: str):
        """A setting of this block or, at any depth, of one in it."""
        return self.values[key] if key in self.values else next(
            (v for b in self.inner if (v := b.find(key)) is not None), None)


_KEY = r"(?:'((?:[^'\\]|\\.)*)'|([^\s='(]+(?: [^\s='(]+)*))"
_SET, _LIST = re.compile(_KEY + r"=(.*)"), re.compile(_KEY + r"\((.*)\)")
_VALUE = re.compile(r"\s*(?:'((?:[^'\\]|\\.)*)'|([^,']*))\s*(?:,|$)")


def _value(quoted, plain):
    """``'text'``, a number, ``true`` or ``false``; anything else stays the text it is."""
    if quoted is not None:
        return re.sub(r"\\(.)", r"\1", quoted)
    plain = plain.strip()
    if plain in ("true", "false"):
        return plain == "true"
    for kind in (int, float):
        try:
            return kind(plain)
        except ValueError:
            pass
    return plain


def _values(text: str) -> list:
    out, at = [], 0
    while at < len(text):
        m = _VALUE.match(text, at)
        if not m or m.end() == at:
            raise ValueError(text)
        out.append(_value(*m.groups()))
        at = m.end()
    return out


def blocks(text: str) -> Block:
    """The outermost block of a project."""
    path = [Block("", 0)]
    for number, line in enumerate(text.splitlines(), 1):
        line, here = line.strip(), path[-1]
        if m := re.fullmatch(r"\$(begin|end) '(.*)'", line):
            if m[1] == "begin":
                here.inner.append(Block(m[2], number))
                path.append(here.inner[-1])
            elif len(path) < 2 or path.pop().name != m[2]:
                raise AedtError(f"line {number}: the block {m[2][:80]!r} ends, and it is not the one that is "
                                "open")
            continue
        try:
            if m := _SET.fullmatch(line):
                (here.values[m[1] or m[2]],) = _values(m[3]) or [""]
            elif m := _LIST.fullmatch(line):
                here.lists.append((m[1] or m[2], _values(m[3])))
            elif line:
                here.odd.append((number, line))
        except ValueError:                                   # a list in brackets, a picture, ...
            here.odd.append((number, line))
    if len(path) > 1:
        raise AedtError(f"the file ends within the block {path[-1].name[:80]!r} of line {path[-1].line}")
    if not path[0].inner:
        raise AedtError("there is no block in the file: it is not a project of the Electronics Desktop")
    return path[0].inner[0]


# -- what the blocks say

SOLUTIONS = {"drivenmodal": "driven", "driventerminal": "driven", "hfss modal network": "driven",
             "hfss terminal network": "driven", "eigenmode": "eigenmode"}
#: The operations that draw a body; the others change one.
PRIMITIVES = {n + "Parameters" for n in ("Box", "Cylinder", "Cone", "Sphere", "Torus", "Rectangle", "Circle",
                                         "Polyline", "Region")}
#: Settings of an operation, and of any condition, that say nothing about the model.
_IDLE = ("KernelVersion",)
_HOUSE = ("ID", "BoundType", "IsComponent", "ParentBndID")
_NONE = (0, "0", "0deg", "0um", "0mm", "0mil")
_XYZ = ("X", "Y", "Z")


def read(path, report: Report, name: str | None = None) -> Design:
    """The design called ``name`` of a project, or the only one that it has."""
    project = blocks(Path(path).read_text(encoding="utf-8", errors="replace"))
    found = {str(b.values.get("Name", b.name)): b for b in project.all("HFSSModel")}
    if not found:
        raise AedtError("the project has no HFSS design")
    if name is None and len(found) > 1:
        raise AedtError(f"the project has the designs {', '.join(found)}: say which one (design=, --design)")
    if name is not None and name not in found:
        raise AedtError(f"the project has no design {name!r}, but {', '.join(found)}")
    name = name or next(iter(found))
    return _Reader(project, found[name], name, report).design


def _take(block: Block, *needed, idle=_IDLE, **usual) -> list:
    """The settings ``needed`` of a block. Those in ``usual`` have to be what they are there, where the block
    has them, and those in ``idle`` do not matter. Any other one is unknown, and so is what it does."""
    for key, v in block.values.items():
        if key in usual:
            if v not in (usual[key] if isinstance(usual[key], tuple) else (usual[key],)):
                raise _Refused(f"its setting {key} = {v}")
        elif key not in needed and key not in idle:
            raise _Refused(f"its setting {key} = {v} is not known")
    if gone := [k for k in needed if k not in block.values]:
        raise _Refused(f"the file does not say its {', '.join(gone)}")
    return [block.values[k] for k in needed]


def _three(pattern: str) -> tuple:
    """The names of three coordinates, which have the axis in the place of ``*``."""
    return tuple(pattern.replace("*", c) for c in _XYZ)


def _axis(v) -> str:
    if str(v).upper() not in _XYZ:
        raise _Refused(f"the axis {v}")
    return str(v).lower()


class _Reader:
    """One design of a project, as records."""

    def __init__(self, project: Block, model: Block, name: str, report: Report):
        self.project, self.model, self.report = project, model, report
        self.design = Design(name=name)
        self.bodies: dict = {}                               # numbers of bodies -> name
        self.faces: dict = {}                                # numbers of faces -> (name, how many it has)
        kind = str(model.values.get("SolutionType", "that the file does not say"))
        if kind.lower() not in SOLUTIONS:
            report.refused("solution", f"of the type {kind}")
        self.design.solution = SOLUTIONS.get(kind.lower(), "driven")
        self.design.metal_wins = model.find("AllowMaterialOverride") is True
        around = model.find("GlobalMaterialEnv")
        if around not in (None, "vacuum", "air"):
            report.refused("the space around the design", f"it is made of {around}")
        self._variables()
        self._bodies()
        self._materials()
        self._conditions()
        self._setups()
        # a body or a condition in a place where none was looked for would be lost without a word
        looked = {id(b) for b in model.at("BoundarySetup", "Boundaries").inner}
        for group in model.at("ModelSetup", "GeometryCore", "GeometryOperations").inner:
            looked |= {id(part) for part in group.all("GeometryPart")}
        for b in model.below():
            if (b.name == "GeometryPart" or "BoundType" in b.values) and id(b) not in looked:
                report.refused(f"line {b.line}: {b.name}", "a body or a condition in a part of the project "
                               "where none is known")
        if rest := [b.name for b in model.inner
                    if b.name not in ("ModelSetup", "BoundarySetup", "AnalysisSetup", "Properties")]:
            report.remark(f"parts of the design that were not read: {', '.join(rest)}")

    def _variables(self) -> None:
        for where in (self.project, self.model, self.model.at("ModelSetup")):
            for key, v in where.at("Properties").lists:
                if key == "VariableProp" and len(v) >= 4:
                    self.design.variables[str(v[0])] = v[3]

    # -- bodies

    def _bodies(self) -> None:
        core = self.model.at("ModelSetup", "GeometryCore")
        if "Units" not in core.values:
            raise AedtError("the design does not say the unit of its drawing")
        self.design.unit = core.values["Units"]
        for group in core.at("GeometryOperations").inner:
            for part in group.all("GeometryPart"):
                name = str(part.at("Attributes").values.get("Name"))
                told = f"line {part.line}: {name}"
                try:
                    if group.name != "ToplevelParts":
                        raise _Refused(f"a part among the {group.name}")
                    self._body(name, told, part)
                except _Refused as e:
                    self.report.refused(told, str(e))
            if group.name in ("UserDefinedModels", "SubModelDefinitions") and group.inner:
                self.report.refused(f"line {group.line}: {group.name}", "3D components, and bodies that a "
                                    "program draws")

    def _body(self, name: str, told: str, part: Block) -> None:
        a = part.at("Attributes").values
        if "NonModel" in str(a.get("Flags", "")):
            self.report.left_out(told, "the design does not count it as part of the model")
            return
        if a.get("PartCoordinateSystem", 1) != 1:
            raise _Refused("it is drawn in a coordinate system of its own")
        made_of = re.fullmatch(r'"(.*)"', str(a.get("MaterialValue")))
        if not made_of:
            raise _Refused(f"its material is {a.get('MaterialValue')}, and not a name")
        operations = part.at("Operations").all("Operation")
        if not operations:
            raise _Refused("the file does not say how it is drawn")
        steps = [self._step(name, op, n == 0) for n, op in enumerate(operations)]
        self.design.steps += steps
        self.design.made_of[name] = made_of[1]
        self.bodies[operations[0].values.get("ID")] = name
        first, count = (operations[0].find(k) for k in ("StartFaceID", "NumFaces"))
        if isinstance(first, int) and isinstance(count, int) and not any(s.kind == "extrude" for s in steps):
            self.faces.update({i: (name, count) for i in range(first, first + count)})

    def _step(self, name: str, op: Block, first: bool) -> Step:
        kind = str(op.values.get("OperationType"))
        given = [b for b in op.inner if b.name.endswith("Parameters")]
        take = getattr(self, "_" + given[0].name[:-10].lower(), None) if len(given) == 1 else None
        if take is None or first != (given[0].name in PRIMITIVES):
            raise _Refused(f"its operation {kind}")
        if op.values.get("IsSuppressed") or op.values.get("ReferenceCoordSystemID", 1) != 1:
            raise _Refused(f"its operation {kind} is switched off or in a coordinate system of its own")
        try:
            step, args = take(given[0])
        except _Refused as e:
            raise _Refused(f"its operation {kind}: {e}") from None
        return Step(step, name, args, f"line {op.line}: {name}, {kind}")

    def _box(self, b):
        v = _take(b, *_three("*Position"), *_three("*Size"))
        return "box", {"origin": v[:3], "size": v[3:]}

    def _cylinder(self, b):
        *at, axis, r, h = _take(b, *_three("*Center"), "WhichAxis", "Radius", "Height", NumSides=_NONE)
        return "cylinder", {"origin": at, "axis": _axis(axis), "radius": r, "height": h}

    def _cone(self, b):
        *at, axis, r, t, h = _take(b, *_three("*Center"), "WhichAxis", "BottomRadius", "TopRadius", "Height")
        return "cone", {"origin": at, "axis": _axis(axis), "bottom": r, "top": t, "height": h}

    def _sphere(self, b):
        *at, r = _take(b, *_three("*Center"), "Radius")
        return "sphere", {"origin": at, "radius": r}

    def _torus(self, b):
        *at, axis, major, minor = _take(b, *_three("*Center"), "WhichAxis", "MajorRadius", "MinorRadius")
        return "torus", {"origin": at, "axis": _axis(axis), "major": major, "minor": minor}

    def _rectangle(self, b):
        *at, axis, w, h = _take(b, *_three("*Start"), "WhichAxis", "Width", "Height", IsCovered=True)
        return "rectangle", {"origin": at, "axis": _axis(axis), "size": [w, h]}

    def _circle(self, b):
        *at, axis, r = _take(b, *_three("*Center"), "WhichAxis", "Radius", IsCovered=True, NumSegments=_NONE)
        return "circle", {"origin": at, "axis": _axis(axis), "radius": r}

    def _polyline(self, b):
        covered, closed = _take(b, "IsPolylineCovered", "IsPolylineClosed")
        if b.at("PolylineXSection").values.get("XSectionType", "None") != "None":
            raise _Refused("a line with a cross-section")
        if other := {s.values.get("SegmentType") for s in b.at("PolylineSegments").inner} - {"Line"}:
            raise _Refused(f"a line with parts of the type {', '.join(map(str, other))}")
        points = [_take(p, *_XYZ) for p in b.at("PolylinePoints").all("PLPoint")]
        if covered and not closed or len(points) < 2:
            raise _Refused("a line that is open or has no points")
        points = points[:-1] if points[0] == points[-1] else points
        return "polygon" if covered else "line", {"points": points}

    def _region(self, b):
        ends = [e + c for c in _XYZ for e in "+-"]
        v = _take(b, *(e + "Padding" for e in ends), *(e + "PaddingType" for e in ends))
        kinds = set(v[6:])
        if len(kinds) != 1 or kinds - {"Percentage Offset", "Absolute Offset"}:
            raise _Refused(f"a region by {', '.join(sorted(map(str, kinds)))}")
        return "region", {"pads": v[:6], "percent": kinds == {"Percentage Offset"}}

    def _translate(self, b):
        return "move", {"by": _take(b, *_three("TranslateVector*"))}

    def _rotate(self, b):
        axis, angle = _take(b, "RotateAxis", "RotateAngle")
        return "turn", {"axis": _axis(axis), "angle": angle}

    def _mirror(self, b):
        v = _take(b, *_three("MirrorBase*"), *_three("MirrorNormal*"))
        return "mirror", {"at": v[:3], "normal": v[3:]}

    def _vectorsweep(self, b):
        return "extrude", {"by": _take(b, *_three("SweepVector*"), DraftAngle=_NONE, idle=(
            *_IDLE, "DraftType", "CheckFaceFaceIntersection"))}

    # -- materials

    def _materials(self) -> None:
        known = {b.name.lower(): b for b in self.project.at("Definitions", "Materials").inner}
        words = {"permittivity": "permittivity", "dielectric_loss_tangent": "loss_tangent",
                 "conductivity": "conductivity", "permeability": "permeability"}
        for name in dict.fromkeys(self.design.made_of.values()):
            b = known.get(name.lower())
            if b is None:
                continue                                     # the converter looks it up among those it knows
            told = f"line {b.line}: material {name}"
            for key in (*words, "magnetic_loss_tangent", "magnetic_saturation"):
                if b.all(key):
                    self.report.refused(told, f"its {key} is not a single number")
            for key in ("magnetic_loss_tangent", "magnetic_saturation"):
                if str(b.values.get(key, 0)) not in ("0", "0.0", "0tesla"):
                    self.report.refused(told, f"a {key} of {b.values[key]}")
            self.design.materials[name] = {
                new: b.values[old] for old, new in words.items() if old in b.values}

    # -- conditions

    def _conditions(self) -> None:
        for b in self.model.at("BoundarySetup", "Boundaries").inner:
            kind = str(b.values.get("BoundType"))
            told = f"line {b.line}: {kind} {b.name}"
            take = getattr(self, "_on_" + kind.lower().replace(" ", "_"), None)
            try:
                if take is None:
                    raise _Refused("a condition of this kind")
                kind, args = take(b)
                self.design.conditions.append(Condition(kind, b.name, self._places(b), args, told))
            except _Refused as e:
                self.report.refused(told, str(e))

    def _places(self, b: Block) -> list:
        out, faces = [], {}
        for key, numbers in b.lists:
            if key not in ("Objects", "Faces"):
                raise _Refused(f"its setting {key} is not known")
            for n in numbers:
                if n not in (self.bodies if key == "Objects" else self.faces):
                    raise _Refused(f"it lies on number {n} of the {key.lower()}, and no body that was read "
                                   "has it")
                if key == "Objects":
                    out.append(Place(self.bodies[n]))
                else:
                    faces.setdefault(self.faces[n], set()).add(n)
        for (body, count), some in faces.items():
            if len(some) < count:
                raise _Refused(f"it lies on {len(some)} of the {count} faces of {body}, and the file does "
                               "not say where they are: draw a sheet there")
            out.append(Place(body))
        if not out:
            raise _Refused("the file does not say where it lies")
        return out

    def _on_perfect_e(self, b):
        _take(b, idle=_HOUSE, InfGroundPlane=False)
        return "perfect e", {}

    def _on_perfect_h(self, b):
        _take(b, idle=_HOUSE)
        return "perfect h", {}

    def _on_radiation(self, b):
        _take(b, idle=_HOUSE, IsFssReference=False, IsForPML=False, UseAdaptiveIE=False, IncidentField=False,
              EnforcedField=False)
        return "radiation", {}

    def _on_finite_conductivity(self, b):
        v = b.values
        _take(b, idle=(*_HOUSE, "UseMaterial", "Material", "Conductivity", "UseThickness", "Thickness"),
              InfGroundPlane=False, Roughness=_NONE, Permeability=(1, "1"))
        metal = {"material": v.get("Material")} if v.get("UseMaterial") else {
            "material": None, "conductivity": v.get("Conductivity")}
        if not any(metal.values()):
            raise _Refused("neither a material nor a conductivity")
        thick = v.get("Thickness") if v.get("UseThickness") else None
        return "finite conductivity", {**metal, "thickness": thick}

    def _on_impedance(self, b):
        r, x = _take(b, "Resistance", "Reactance", idle=_HOUSE, InfGroundPlane=False)
        return "impedance", {"resistance": r, "reactance": x}

    def _on_lumped_rlc(self, b):
        uses = {"resistance": ("UseResist", "Resistance"), "inductance": ("UseInduct", "Inductance"),
                "capacitance": ("UseCap", "Capacitance")}
        (kind,) = _take(b, "RLC Type", idle=(*_HOUSE, *(k for pair in uses.values() for k in pair)))
        if kind not in ("Parallel", "Serial"):
            raise _Refused(f"elements connected as {kind}")
        return "rlc", {"line": self._line(b.at("CurrentLine")), "parallel": kind == "Parallel",
                       **{n: b.values.get(key) for n, (use, key) in uses.items() if b.values.get(use)}}

    def _line(self, b: Block) -> list:
        """The two ends of a line, which are known if they are points and not parts of the drawing."""
        ends = b.all("GeometryPosition")
        if len(ends) != 2:
            raise _Refused("the file does not say its line")
        idle = ("EntityID", "FacetedBodyTriangleIndex", "TriangleVertexIndex", "hasXYZ", "UParam", "VParam")
        return [_take(e, *_three("*Position"), idle=idle, PositionType="AbsolutePosition",
                      IsAttachedToEntity=False) for e in ends]

    def _modes(self, b: Block) -> list:
        if not (modes := b.at("Modes").inner):
            raise _Refused("a port without modes (a terminal)")
        return modes

    def _on_lumped_port(self, b):
        (to,) = _take(b, "Impedance", idle=(*_HOUSE, "ShowReporterFilter", "RenormalizeAllTerminals"),
                      DoDeembed=False)
        modes = self._modes(b)
        if len(modes) != 1:
            raise _Refused("a lumped port with several modes")
        return "lumped port", {"impedance": to, "line": self._line(modes[0].at("IntLine"))}

    def _on_wave_port(self, b):
        idle = (*_HOUSE, "ShowReporterFilter", "RenormalizeAllTerminals", "UseLineModeAlignment")
        (count,) = _take(b, "NumModes", idle=idle, DoDeembed=False, UseLineAlignment=False,
                         UseAnalyticAlignment=False)
        modes = self._modes(b)
        to = {m.values.get("RenormImp") for m in modes}
        if len(modes) != count or len(to) != 1:
            raise _Refused("modes that refer to different impedances")
        line, (to,) = modes[0].at("IntLine"), to
        return "wave port", {"impedance": 50 if to is None else to, "line": self._line(line) if line.inner
                             else None, "modes": count, "renormalize": to is not None}

    # -- solutions

    def _setups(self) -> None:
        for b in self.model.at("AnalysisSetup", "SolveSetups").inner:
            if b.values.get("Enabled") is False:
                self.report.left_out(f"line {b.line}: setup {b.name}", "it is switched off")
                continue
            sweeps = []
            for s in b.at("Sweeps").inner:
                told = f"line {s.line}: sweep {s.name} of setup {b.name}"
                if s.values.get("IsEnabled") is False:
                    self.report.left_out(told, "it is switched off")
                    continue
                for r in s.at("SweepRanges").inner or [s]:
                    try:
                        sweeps.append(self._range(r.values))
                    except _Refused as e:
                        self.report.refused(told, str(e))
            freq = b.values.get("MinimumFrequency" if self.design.solution == "eigenmode" else "Frequency")
            self.design.setups.append(Setup(b.name, freq, b.values.get("NumModes"), sweeps))

    def _range(self, v: dict) -> tuple:
        kind, first = v.get("RangeType"), v.get("RangeStart")
        last, count, step = {"LinearCount": (v.get("RangeEnd"), v.get("RangeCount"), None),
                             "LinearStep": (v.get("RangeEnd"), None, v.get("RangeStep")),
                             "SinglePoints": (first, 1, None)}.get(kind, (None,) * 3)
        if first is None or last is None or count is None and step is None:
            raise _Refused(f"a range of the type {kind}, or one that does not say its ends and steps")
        return first, last, None if kind == "SinglePoints" else count, step
