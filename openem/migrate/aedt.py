# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""HFSS projects (``.aedt``, ``.aedtz``) as the records of an HFSS design.

A project is a text of nested blocks, ``$begin 'name'`` to ``$end 'name'``, with lines ``key=value`` and
``key(value, value)`` in them. :func:`blocks` reads the text, and the rest of this file looks up what the
records of :mod:`openem.migrate.hfss_design` need. Only what is known by its name is taken over: any other
operation, boundary condition or setting of one is reported as not supported, with its line, and blocks that
are not looked at are named in a remark.

How a project tells its drawing. Every body is a list of operations, each with a number. A body that another
one takes up is kept among the ``OperandParts``, with what made it. A copy begins with the operation that took
it, and the original holds a mark at that place of its own list, because it may change later. Faces are
numbered, and so are the new faces that an operation leaves; :data:`FACES` is the order in which those of
a body come that is drawn in one step.

Not taken over: coordinate systems of their own, 3D components, bodies that were imported or lost their
history (they are in the file in the format of a CAD kernel), designs of other kinds than the finite element
solver of HFSS, and the numbers of faces whose place the file does not tell."""

from __future__ import annotations

import re
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from .hfss_design import Condition, Design, Place, Setup, Step
from .report import Report

#: The largest project that is read, in bytes of text, and its longest line. Those of real designs have a few
#: megabytes at most, and reading takes about 25 times the size of the text in memory.
LARGEST, LONGEST = 50_000_000, 1_000_000


class AedtError(ValueError):
    """A project that cannot be read."""


class _Refused(Exception):
    """A part of a project that cannot be taken over."""


# -- the text

def text_of(path) -> str:
    """The text of a project. One with its results is a zip file (``.aedtz``): the project is read from there,
    and nothing that is in it is written to the disk."""
    path = Path(path)
    try:
        if path.suffix.lower() != ".aedtz":
            with open(path, "rb") as f:
                raw = f.read(LARGEST + 1)
        else:
            with zipfile.ZipFile(path) as z:
                found = [i for i in z.infolist() if i.filename.lower().endswith(".aedt")]
                if len(found) != 1:
                    raise AedtError(f"{path.name} holds {len(found)} projects, and not one")
                with z.open(found[0]) as f:
                    raw = f.read(LARGEST + 1)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as e:
        raise AedtError(f"{path.name} cannot be unpacked: {e}") from None
    if len(raw) > LARGEST:
        raise AedtError(f"{path.name} holds more than {LARGEST // 1_000_000} MB of text")
    return raw.decode("utf-8", errors="replace")


@dataclass
class Block:
    """A block: its settings, its lines ``key(a, b)`` and ``key[2: a, b]`` as ``(key, [a, b])``, and the
    blocks in it. ``odd`` holds the lines that are none of these."""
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

    def list(self, key: str) -> list:
        """The values of a line ``key(a, b)``, or none."""
        return next((v for k, v in self.lists if k == key), [])

    def find(self, key: str):
        """A setting of this block or, at any depth, of one in it."""
        return self.values[key] if key in self.values else next(
            (v for b in self.inner if (v := b.find(key)) is not None), None)


_KEY = r"(?:'((?:[^'\\]|\\.)*)'|([^\s='(]+(?: [^\s='(]+)*))"
_SET, _LIST = re.compile(_KEY + r"=(.*)"), re.compile(_KEY + r"(?:\((.*)\)|\[\d+:(.*)\])")
# a text, a list with a name, as "oa(Min='1mm', Max='2mm')", which stays as it is, or anything else
_VALUE = re.compile(r"\s*(?:'((?:[^'\\]|\\.)*)'|(\w+\((?:'(?:[^'\\]|\\.)*'|[^'()])*\)|[^,'(]*))\s*(?:,|$)")


def _value(quoted, plain):
    """``'text'``, a number, ``true`` or ``false``, which also come as texts; anything else stays the text it
    is."""
    if quoted in ("True", "False"):
        return quoted == "True"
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
        if len(line) > LONGEST:
            raise AedtError(f"line {number} has {len(line)} characters")
        if m := re.fullmatch(r"\$(begin|end) '(.*)'", line):
            if m[1] == "begin":
                here.inner.append(Block(m[2], number))
                path.append(here.inner[-1])
            elif len(path) < 2 or path.pop().name != m[2]:
                raise AedtError(f"line {number}: the block {m[2][:80]!r} ends, and it is not the one that is "
                                "open")
            elif len(path) == 1:
                break                                        # files that the program attaches follow
            continue
        try:
            if m := _SET.fullmatch(line):
                (here.values[m[1] or m[2]],) = _values(m[3]) or [""]
            elif m := _LIST.fullmatch(line):
                here.lists.append((m[1] or m[2], _values(m[3] if m[4] is None else m[4])))
            elif line:
                here.odd.append((number, line))
        except ValueError:                                   # pairs of numbers, a picture, ...
            here.odd.append((number, line))
    if len(path) > 1:
        raise AedtError(f"the file ends within the block {path[-1].name[:80]!r} of line {path[-1].line}")
    if not path[0].inner:
        raise AedtError("there is no block in the file: it is not a project of the Electronics Desktop")
    return path[0].inner[0]


# -- what the blocks say

SOLUTIONS = {"drivenmodal": "driven", "driventerminal": "driven", "hfss modal network": "driven",
             "hfss terminal network": "driven", "hfss hybrid modal network": "driven",
             "hfss hybrid terminal network": "driven", "eigenmode": "eigenmode"}
#: Solutions of an HFSS design that are no field in a volume.
OTHER = {"sbr+": "it shoots rays at bodies that are large against the wavelength"}
#: The operations that draw a body; the others change one.
PRIMITIVES = ("Box", "Cylinder", "Cone", "Sphere", "Torus", "Rectangle", "Circle", "Polyline", "Region",
              "CloneFrom")
#: What the program numbers one after the other, beginning with ``StartFaceID``.
FACES = {"box": ("z+", "z-", "y-", "x-", "y+", "x+"), "cylinder": ("round", "start", "end")}
#: Settings of an operation, and of any condition, that say nothing about the model.
_IDLE = ("KernelVersion", "TargetID")
_HOUSE = ("ID", "BoundType", "IsComponent", "ParentBndID")
_PORT = ("ShowReporterFilter", "RenormalizeAllTerminals", "UseLineModeAlignment", "DeembedDist",
         "ImpedanceType", "SpecifyWaveDirection", "WaveDirectionComputed", "SpecifiedWaveDirectionFlip",
         "UserDefinedDirActive", "UserDefinedDirEnable", "UserDefinedDirComputed", "UserDefinedDirFlip")
_NONE = (0, "0", "0deg", "0um", "0mm", "0mil", "0in", "0cm", "0meter")
_XYZ = ("X", "Y", "Z")
#: Parts of a design that are read, and others that say nothing about what is solved.
_READ = ("ModelSetup", "BoundarySetup", "AnalysisSetup", "Properties")
_QUIET = ("DrivenOptions", "OutputVariable", "Solutions", "PortFieldDisplay", "FieldsReporter",
          "SolutionManager", "UserDefinedSolutionMgr", "DatasetSolutionMgr", "AnimationSetups")


def read(path, report: Report, name: str | None = None) -> Design:
    """The design called ``name`` of a project, or the only one that it has."""
    project = blocks(text_of(path))
    found = {str(b.values.get("Name", b.name)): b for b in project.all("HFSSModel")}
    if not found:
        other = sorted({b.name.removesuffix("Model") for b in project.inner
                        if "Name" in b.values and b.name.endswith(("Model", "Circuit"))})
        raise AedtError("the project has no HFSS design" + (
            f", but designs of the kind {', '.join(other)}" if other else ""))
    if name is None and len(found) > 1:
        raise AedtError(f"the project has the designs {', '.join(found)}: say which one (design=, --design)")
    if name is not None and name not in found:
        raise AedtError(f"the project has no design {name!r}, but {', '.join(found)}")
    name = name or next(iter(found))
    kind = str(found[name].values.get("SolutionType"))
    if kind.lower() in OTHER:
        raise AedtError(f"the design {name} is of the kind {kind}: {OTHER[kind.lower()]}, and OpenEM solves "
                        "for the field")
    try:
        return _Reader(project, found[name], name, report).design
    except RecursionError:
        raise AedtError("its bodies are made of each other without an end") from None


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


@dataclass
class _Part:
    """A body: its name in the drawing and its operations ``(number, step, bodies that it takes)``. The mark
    of a copy has no step. ``of`` is the body that it is a copy of and the number of that mark, ``why`` what
    cannot be taken over, ``foreign`` whether it belongs to a 3D component, ``faces`` the numbers of its
    faces, and ``count`` how many it has in the end."""
    name: str
    told: str
    top: bool
    rows: list = field(default_factory=list)
    of: tuple | None = None
    why: str | None = None
    foreign: bool = False
    faces: set = field(default_factory=set)
    count: int | None = None


class _Reader:
    """One design of a project, as records."""

    def __init__(self, project: Block, model: Block, name: str, report: Report):
        self.project, self.model, self.report = project, model, report
        self.design = Design(name=name)
        self.parts: dict = {}                                # number -> _Part
        self.marks: dict = {}                               # number of the mark of a copy -> how it was taken
        kind = str(model.values.get("SolutionType", "that the file does not say"))
        if kind.lower() not in SOLUTIONS:
            report.refused("solution", f"of the type {kind}")
        self.design.solution = SOLUTIONS.get(kind.lower(), "driven")
        self.design.metal_wins = model.values.get("Allow Material Override") is True
        around = model.find("GlobalMaterialEnv")
        if around not in (None, "vacuum", "air"):
            report.refused("the space around the design", f"it is made of {around}")
        if model.at("TemperatureSettings").values.get("IncludeTemperatureDependence"):
            report.refused("the temperature", "materials that change with it")
        for a in model.at("ArrayDefinition").all("ArrayObject"):
            report.refused(f"line {a.line}: {a.name}", "a finite array, solved cell by cell")
        for a in model.at("CableSetup", "CableManager", "Harneses").inner:
            report.refused(f"line {a.line}: {a.name}", "a cable harness")
        self._variables()
        self._bodies()
        self._materials()
        self._conditions()
        self._setups()
        # a body or a condition in a place where none was looked for would be lost without a word
        looked = {id(b) for b in model.at("BoundarySetup", "Boundaries").inner}
        for group in model.at("ModelSetup", "GeometryCore", "GeometryOperations").inner:
            looked |= {id(part) for part in group.all("GeometryPart")}
        own = {id(b) for b in model.at("3DComponent").below()}   # reported as 3D components already
        for b in model.below():
            if (b.name == "GeometryPart" or "BoundType" in b.values) and id(b) not in looked | own:
                report.refused(f"line {b.line}: {b.name}", "a body or a condition in a part of the project "
                               "where none is known")
        if setups := [b.name for b in model.at("Optimetrics", "OptimetricsSetups").inner]:
            report.remark(f"{', '.join(setups)}: the design is taken over with its variables as they are")
        if rest := [b.name for b in model.inner if b.name not in (*_READ, *_QUIET, "Optimetrics")
                    and any(i.inner or i.lists for i in b.inner)]:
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
        groups = core.at("GeometryOperations").inner
        for group in groups:
            for part in group.all("GeometryPart"):
                self._part(part, group.name)
        for group in groups:
            if group.name == "UserDefinedModels" and group.inner:
                names = [p.name for p in self.parts.values() if p.foreign] or ["of none"]
                n = len(group.inner)
                self.report.refused(f"line {group.line}: 3D components, or bodies that a program draws ({n})",
                                    f"their bodies {', '.join(names)} are in the file in the format of a CAD "
                                    "kernel only")
        for p in self.parts.values():
            try:
                self._settle(p)
            except _Refused as e:
                p.why = p.why or str(e)
        # what is made with a body that cannot be drawn cannot be drawn either
        found = True
        while found:
            found = False
            for p in self.parts.values():
                takes = {n for _, _, more in p.rows for n in more} | ({p.of[0]} if p.of else set())
                for n in takes if p.why is None else ():
                    other = self.parts.get(n)
                    if other.why is not None:
                        p.why = f"it is made with {other.told}, and there {other.why}"
                        found = True
                        break
        for number, p in self.parts.items():
            if p.top and p.why is None:
                self._draw(number)
            elif p.top and not p.foreign:
                self.report.refused(p.told, p.why)

    def _part(self, part: Block, group: str) -> None:
        """Look through the operations of a body."""
        a, top = part.at("Attributes").values, group == "ToplevelParts"
        name, operations = str(a.get("Name")), part.at("Operations").inner
        told = f"line {part.line}: {name}"
        number = operations[0].values.get("ParentPartID") if operations else None
        if top and "NonModel" in str(a.get("Flags", "")):
            self.report.left_out(told, "the design does not count it as part of the model")
            return
        if part.at("PhysicsAttributes").values.get("SuppressedForPhysics"):
            self.report.left_out(told, "it is switched off")
            return
        if group not in ("ToplevelParts", "OperandParts"):
            self.report.refused(told, f"a part among the {group}")
            return
        if number is None or number in self.parts:
            self.report.refused(told, "the file does not say how it is drawn")
            return
        p = self.parts[number] = _Part(name if top else f"{name}#{number}", told, top)
        try:
            if a.get("PartCoordinateSystem", 1) != 1:
                raise _Refused("it is drawn in a coordinate system of its own")
            if a.get("ShellElement"):
                raise _Refused("a shell with a thickness")
            if a.get("SurfaceMaterialValue", '""') != '""':
                raise _Refused(f"its surface is made of {a['SurfaceMaterialValue']}")
            if top:
                made_of = re.fullmatch(r'"(.*)"', str(a.get("MaterialValue")))
                if not made_of:
                    raise _Refused(f"its material is {a.get('MaterialValue')}, and not a name")
                self.design.made_of[name] = made_of[1]
            self._operations(p, number, operations)
        except _Refused as e:
            p.why = str(e)

    def _operations(self, p: _Part, number: int, operations: list) -> None:
        covers = [op for op in operations if op.values.get("OperationType") == "CoverLines"]
        if covers and not operations[0].at("RectangleParameters").values and not operations[0].at(
                "CircleParameters").values and not operations[0].at("PolylineParameters").values:
            raise _Refused("its operation CoverLines: it covers no rectangle, circle or line")
        for n, op in enumerate(operations):
            kind, mine = str(op.values.get("OperationType")), op.values.get("ID")
            given = [b for b in op.inner if b.name.endswith("Parameters")]
            what = given[0].name[:-10] if len(given) == 1 else ""
            if op.name == "CloneToOperation":                # a copy is taken here
                if given and given[0].values.get("CreateNewObjects") is not True:
                    raise _Refused(f"its operation {kind}: copies that become one body with it")
                p.rows.append((mine, None, ()))
                self.marks[mine] = given[0] if given else op
                continue
            take = getattr(self, "_" + what.lower(), None) if op.name == "Operation" else None
            if any(op is c for c in covers):
                continue                                     # the sheet was drawn with its area
            if take is None or (n == 0) != (what in PRIMITIVES):
                p.foreign = what == "ExternalBody"
                raise _Refused(f"its operation {kind}" + (
                    ": a body that was imported, or that lost its history, is in the file in the format of a "
                    "CAD kernel only" if what == "NativeBody" else ""))
            if op.values.get("IsSuppressed") or op.values.get("ReferenceCoordSystemID", 1) != 1:
                raise _Refused(f"its operation {kind} is switched off or in a coordinate system of its own")
            try:
                if what in ("Rectangle", "Circle") and not covers:
                    raise _Refused("an outline without an area")
                self.covered, self.number = bool(covers), number
                step, args, *takes = take(given[0])
                faces = self._new_faces(step, covers[0] if covers and not n else op)
            except _Refused as e:
                raise _Refused(f"its operation {kind}: {e}") from None
            p.rows.append((mine, Step(step, p.name, args, f"line {op.line}: {p.name}, {kind}", faces),
                           takes[0] if takes else ()))
            if what == "CloneFrom":
                p.of = (given[0].values["SourceID"], op.values.get("PlaceHolderOpnId"))
        for op in reversed(operations):
            p.count = op.at("OperationIdentity", "Topology").values.get("NumFaces")
            if p.count is not None:
                break

    def _settle(self, p: _Part) -> None:
        """Turn the numbers of other bodies into their names, and say where a copy goes."""
        for _, step, takes in p.rows:
            for n in takes:
                if n not in self.parts or self.parts[n].top:
                    raise _Refused(f"it takes the body {n}, which is not among those that were used up")
            if step is not None and step.kind == "sweep":
                path = self.parts.get(step.args["along"])
                steps = path.rows if path else []
                if len(steps) != 1 or steps[0][1] is None or steps[0][1].kind != "line":
                    raise _Refused("it is swept along something else than a line")
                step.args["along"] = steps[0][1].args["points"]
            elif takes:
                step.args["others"] = [self.parts[n].name for n in takes]
        if p.of is None:
            return
        source, b, copy = self.parts.get(p.of[0]), self.marks.get(p.of[1]), p.rows[0][1]
        if source is None or b is None or all(mine != p.of[1] for mine, _, _ in source.rows):
            raise _Refused("the file does not say of what it is a copy, or when it was taken")
        idle = ("KernelVersion", "ClonedEntity", "NumClones")
        n, how = copy.args.pop("which") + 1, b.name[:-10]
        copy.args["of"] = source.name

        def far(v):
            return v if n == 1 else f"{n}*({v})"
        if how == "DuplicateAroundAxis":
            axis, angle = _take(b, "WhichAxis", "AngleStr", idle=idle, CreateNewObjects=True)
            on = Step("turn", p.name, {"axis": _axis(axis), "angle": far(angle)}, copy.told)
        elif how == "DuplicateToAlongLine":
            by = _take(b, *_three("*Component"), idle=idle, CreateNewObjects=True)
            on = Step("move", p.name, {"by": [far(v) for v in by]}, copy.told)
        elif how == "CloneTo":
            return
        else:
            raise _Refused(f"a copy taken by {how}")
        p.rows.insert(1, (None, on, ()))

    def _new_faces(self, step: str, op: Block) -> dict:
        """The numbers of the faces that an operation leaves, each with what is known about its place."""
        where = op.at("OperationIdentity")
        first, count = (where.values.get(k) for k in ("StartFaceID", "NumNewFaces"))
        if step == "copy":
            pairs = [line for _, line in where.at("CloneFromOperationIdentityHelper").odd
                     if line.startswith("CloneFaces(")]
            return {int(b): int(a) for line in pairs for a, b in re.findall(r"'(\d+)'='(\d+)'", line)}
        names = FACES.get(step, ("sheet",) if step in ("rectangle", "circle") else ())
        out = {}
        if isinstance(first, int) and first >= 0 and isinstance(count, int) and 0 <= count <= 1000:
            out = {first + n: names[n] if len(names) == count else None for n in range(count)}
        for face in where.at("GeomTopolBasedOperationIdentityHelper", "NewFaces").all("Face"):
            at = face.at("FaceGeomTopol", "FaceGeometry").list("FcUVMid")
            if len(at) == 3:
                out[face.values.get("ID")] = tuple(at)
        return out

    def _draw(self, number: int, upto=None) -> None:
        """Put the operations of a body into the drawing, up to the mark ``upto`` or all of them, and before
        each one the bodies that it takes."""
        p = self.parts[number]
        while p.rows and (upto is None or any(mine == upto for mine, _, _ in p.rows)):
            mine, step, takes = p.rows[0]
            if p.of and step is not None and step.kind == "copy":
                self._draw(p.of[0], p.of[1])
                if p.rows and p.rows[0][1] is step:
                    raise AedtError(f"{p.told}: the file does not say when it was copied")
                continue
            p.rows.pop(0)
            for n in takes:
                self._draw(n)
                p.faces |= self.parts[n].faces
            if step is None:
                for other in self.parts.values():
                    if other.of == (number, mine) and other.rows and other.why is None:
                        self._put(other, other.rows.pop(0)[1])
            else:
                self._put(p, step)

    def _put(self, p: _Part, step: Step) -> None:
        self.design.steps.append(step)
        p.faces |= set(step.faces)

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
        *at, axis, w, h = _take(b, *_three("*Start"), "WhichAxis", "Width", "Height")
        return "rectangle", {"origin": at, "axis": _axis(axis), "size": [w, h]}

    def _circle(self, b):
        *at, axis, r = _take(b, *_three("*Center"), "WhichAxis", "Radius", NumSegments=_NONE)
        return "circle", {"origin": at, "axis": _axis(axis), "radius": r}

    def _points(self, b: Block) -> list:
        if b.at("PolylineXSection").values.get("XSectionType", "None") != "None":
            raise _Refused("a line with a cross-section")
        if other := {s.values.get("SegmentType") for s in b.at("PolylineSegments").inner} - {"Line"}:
            raise _Refused(f"a line with parts of the type {', '.join(map(str, other))}")
        points = [_take(p, *_XYZ) for p in b.at("PolylinePoints").all("PLPoint")]
        if len(points) < 2:
            raise _Refused("a line without points")
        return points

    def _polyline(self, b):
        (closed,) = _take(b, "IsPolylineClosed")
        points = self._points(b)
        if self.covered and not closed:
            raise _Refused("an area within a line that is open")
        points = points[:-1] if self.covered and points[0] == points[-1] else points
        return "polygon" if self.covered else "line", {"points": points}

    def _region(self, b):
        ends = [e + c for c in _XYZ for e in "+-"]
        v = _take(b, *(e + "Padding" for e in ends), *(e + "PaddingType" for e in ends))
        kinds = set(v[6:])
        if len(kinds) != 1 or kinds - {"Percentage Offset", "Absolute Offset"}:
            raise _Refused(f"a region by {', '.join(sorted(map(str, kinds)))}")
        return "region", {"pads": v[:6], "percent": kinds == {"Percentage Offset"}}

    def _clonefrom(self, b):
        source, which = _take(b, "SourceID", "WhichClone")
        return "copy", {"of": source, "which": which}

    def _tools(self, b: Block) -> tuple:
        """The bodies that one takes up. Where the program keeps them, the file names copies that it made."""
        (body,) = _take(b, "BlankPart", idle=(*_IDLE, "KeepOriginals", "TurnOnNBodyBoolean", "NumToolParts"))
        if body != self.number or not (tools := b.list("ToolParts")):
            raise _Refused("the file does not say with which bodies")
        return {"others": tools, "keep": False}, tools

    def _unite(self, b):
        return "unite", *self._tools(b)

    def _subtract(self, b):
        return "subtract", *self._tools(b)

    def _intersect(self, b):
        return "intersect", *self._tools(b)

    def _pathsweep(self, b):
        profile, path = _take(b, "ProfileID", "PathID", DraftAngle=_NONE, TwistAngle=_NONE, idle=(
            *_IDLE, "DraftType", "CheckFaceFaceIntersection", "ClearAllIDs"))
        if profile != self.number:
            raise _Refused("the file does not say what is swept")
        return "sweep", {"along": path}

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
            told, values = f"line {b.line}: material {name}", {}
            for key in (*words, "magnetic_loss_tangent", "magnetic_saturation"):
                v = b.values.get(key)
                if three := b.all(key):
                    v = {three[0].values.get(f"component{n}") for n in (1, 2, 3)}
                    v = v.pop() if len(v) == 1 else None
                if isinstance(v, str) and "Freq" in v:
                    v = self._table(v)
                if v is None and (b.all(key) or key in b.values):
                    self.report.refused(told, f"its {key} is not a single number")
                elif v is not None:
                    values[key] = v
            for key in ("magnetic_loss_tangent", "magnetic_saturation"):
                if str(values.get(key, 0)) not in ("0", "0.0", "0tesla"):
                    self.report.refused(told, f"a {key} of {values[key]}")
            self.design.materials[name] = {new: values[old] for old, new in words.items() if old in values}

    def _table(self, text: str):
        """The value of ``pwl(table, Freq)`` where the table has the same one at every frequency."""
        m = re.fullmatch(r"pwl\(\s*([$\w]+)\s*,\s*Freq\s*\)", text)
        for where in (self.project.at("ProjectDatasets"), self.model.at("ModelSetup", "DesignDatasets")):
            rows = where.at("DatasetDefinitions", m[1] if m else "").at("Coordinates").inner
            values = {r.list("CoordPoint")[1] if len(r.list("CoordPoint")) == 2 else None for r in rows}
            if len(values) == 1:
                return values.pop()
        return None

    # -- conditions

    def _conditions(self) -> None:
        self.owner = {n: number for number, p in self.parts.items() if p.top and p.why is None
                      for n in p.faces}
        rows = self.model.at("BoundarySetup", "Boundaries").inner
        self.terminals = {}
        for b in rows:
            if b.values.get("BoundType") == "Terminal":
                self.terminals.setdefault(b.values.get("ParentBndID"), []).append(b)
        ports = {b.values.get("ID") for b in rows if b.values.get("WavePortType") == "Terminal"}
        for b in rows:
            kind = str(b.values.get("BoundType"))
            told = f"line {b.line}: {kind} {b.name}"
            take = getattr(self, "_on_" + kind.lower().replace(" ", "_"), None)
            if kind == "Terminal" and b.values.get("ParentBndID") in ports:
                continue                                     # it goes with its port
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
            if key in ("ReporterFilter", "TerminalIDList"):
                continue
            if key not in ("Objects", "Faces"):
                raise _Refused(f"its setting {key} is not known")
            for n in numbers:
                if key == "Objects":
                    p = self.parts.get(n)
                    if p is None or not p.top or p.why is not None:
                        raise _Refused(f"it lies on the body {n}" + (f", {p.name}, which is not drawn" if p
                                                                    else ", which is not there"))
                    out.append(Place(p.name))
                elif n not in self.owner:
                    raise _Refused(f"it lies on the face {n}, and the file does not say where that is")
                else:
                    faces.setdefault(self.owner[n], set()).add(n)
        for body, some in faces.items():
            p = self.parts[body]
            out += [Place(p.name)] if len(some) == p.count else [Place(p.name, face=n) for n in sorted(some)]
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
        _take(b, idle=(*_HOUSE, "UseMaterial", "Material", "Conductivity", "Permeability", "UseThickness",
                       "Thickness", "IsInternal"), InfGroundPlane=False, IsTwoSided=False, Roughness=_NONE)
        if abs(float(v.get("Permeability", 1)) - 1) > 0.01:
            raise _Refused(f"its setting Permeability = {v['Permeability']}")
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
        return "rlc", {"line": self._line(b, b.at("CurrentLine")), "parallel": kind == "Parallel",
                       **{n: b.values.get(key) for n, (use, key) in uses.items() if b.values.get(use)}}

    def _line(self, b: Block, line: Block) -> list | None:
        """The two ends of a line. An end that is fixed to an edge or a corner has its place in the file as
        well, but for older files, which say that it has none."""
        ends = line.all("GeometryPosition")
        if len(ends) != 2:
            raise _Refused("the file does not say its line")
        if any(e.values.get("IsAttachedToEntity") and e.values.get("hasXYZ") is not True for e in ends):
            self.report.remark(f"{b.name}: its line runs between parts of the drawing, and the file does not "
                               "say where, nor which end is the positive one")
            return None
        idle = ("IsAttachedToEntity", "EntityID", "FacetedBodyTriangleIndex", "TriangleVertexIndex", "hasXYZ",
                "UParam", "VParam", "PositionType")
        return [_take(e, *_three("*Position"), idle=idle) for e in ends]

    def _modes(self, b: Block) -> list:
        if not (modes := b.at("Modes").inner):
            raise _Refused("a port without modes (a terminal)")
        return modes

    def _on_lumped_port(self, b):
        (to,) = _take(b, "Impedance", idle=(*_HOUSE, *_PORT), DoDeembed=False)
        modes = self._modes(b)
        if len(modes) != 1:
            raise _Refused("a lumped port with several modes")
        line = modes[0].at("IntLine")
        return "lumped port", {"impedance": to, "line": self._line(b, line) if line.inner else None}

    def _on_wave_port(self, b):
        v = b.values
        (count,) = _take(b, "NumModes", idle=(*_HOUSE, *_PORT, "DoDeembed"),
                         WavePortType=("Modal", "Terminal"), PECCapPartID=-1,
                         UseLineAlignment=False, UseAnalyticAlignment=False)
        out = {"line": None, "modes": count}
        if v.get("DoDeembed"):
            out["shift"] = v.get("DeembedDist")
        if v.get("WavePortType") == "Terminal":
            rows = self.terminals.get(v.get("ID"), [])
            to = {t.values.get("TerminalResistance") for t in rows}
            if len(rows) != count or len(to) != 1:
                raise _Refused("terminals that refer to different impedances, or not one for each mode")
            return "wave port", {**out, "impedance": to.pop(), "renormalize": True,
                                 "terminals": [t.name for t in rows]}
        modes = self._modes(b)
        to = {m.values.get("RenormImp") for m in modes}
        if len(modes) != count or len(to) != 1:
            raise _Refused("modes that refer to different impedances")
        line, (to,) = modes[0].at("IntLine"), to
        return "wave port", {**out, "impedance": 50 if to is None else to, "renormalize": to is not None,
                             "line": self._line(b, line) if line.inner else None}

    # -- solutions

    def _setups(self) -> None:
        for b in self.model.at("AnalysisSetup", "SolveSetups").inner:
            if b.values.get("IsEnabled") is False:
                self.report.left_out(f"line {b.line}: setup {b.name}", "it is switched off")
                continue
            sweeps, lowest = [], None
            for s in b.at("Sweeps").inner:
                told = f"line {s.line}: sweep {s.name} of setup {b.name}"
                if s.values.get("IsEnabled") is False:
                    self.report.left_out(told, "it is switched off")
                    continue
                lowest = lowest or s.values.get("MinSolvedFreq")
                for r in (s, *s.at("SweepRanges").inner):
                    try:
                        sweeps.append(self._range(r.values))
                    except _Refused as e:
                        self.report.refused(told, str(e))
            freq = b.values.get("MinimumFrequency" if self.design.solution == "eigenmode" else "Frequency")
            self.design.setups.append(Setup(b.name, freq, b.values.get("NumModes"), sweeps, lowest))

    def _range(self, v: dict) -> tuple:
        kind, first = v.get("RangeType"), v.get("RangeStart")
        last, count, step = {"LinearCount": (v.get("RangeEnd"), v.get("RangeCount"), None),
                             "LinearStep": (v.get("RangeEnd"), None, v.get("RangeStep")),
                             "SinglePoints": (first, 1, None)}.get(kind, (None,) * 3)
        if first is None or last is None or count is None and step is None:
            raise _Refused(f"a range of the type {kind}, or one that does not say its ends and steps")
        return first, last, None if kind == "SinglePoints" else count, step
