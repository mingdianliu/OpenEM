# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""COMSOL models in the program's own format (``.mph``) as the tree of :mod:`openem.migrate.tree`.

Such a file is a zip archive. Its member ``dmodel.xml`` has the model as it stands: every feature with its
settings, and its selections by COMSOL's own numbers. What the steps of a geometry left is there as well, as a
file in the form of :mod:`openem.migrate.geometry_file`. So the steps are not carried out again, and the
numbers of domains and faces are not found by a rule. A Java file says in which order a model was made and
solved; here ``study`` counts the studies in the order in which the program shows them.

The form of ``dmodel.xml`` is not documented. What is read here was found in files of COMSOL 6.3 and later, by
comparing them with the Java files of the same models. What does not fit is an error that says so.

Nothing is unpacked to the disk and nothing in the file is run. Only the members that are needed are read, up
to the limits below."""

from __future__ import annotations

import os
import re
import zipfile
import zlib
from xml.etree.ElementTree import Element, TreeBuilder
from xml.parsers import expat

from .geometry_file import Held
from .tree import Chosen, Node

#: The member with the model, the one with its title, and the one with the version of the program.
MODEL, ABOUT, VERSION = "dmodel.xml", "modelinfo.xml", "fileversion"
#: At most so many members, so many bytes in one that is read, and so many times its size in the archive. The
#: models at hand have up to 228 members, 3 MB of XML and a ratio of 17.
MEMBERS, BYTES, RATIO = 100_000, 256 * 2**20, 200
#: So deep the elements of the XML may lie in each other, and so many may there be.
DEPTH, ELEMENTS = 200, 5_000_000
#: Elements that hold results, solvers, pictures and the like, which are often most of the file.
UNREAD = frozenset((
    "Results", "SolverSequenceList", "ViewList", "FrameList", "ShapeList", "ElemList", "WeakList", "InitList",
    "IntRuleList", "ElementSetList", "BatchList", "FileResourceList", "History", "SavePointDataList",
    "BEMFeatureList", "EventList", "FieldList", "OdeList", "Thermodynamics", "OptSequence",
    "AppBuilderFeatureList", "GeomManagerNative", "FeatureInfoList", "InformationList",
    "SketchSnapshotDataList", "GeomObjectList", "assocMaps", "inverseAssocMaps"))
#: The bits of a selection that say that it holds everything, the space around, and that nobody can change it.
ALL, VOIDS, FIXED = 16, 256, 1
#: The lists of the file that hold features, and the names of these lists in the tree.
LISTS = {"PhysicsList": "physics", "MaterialList": "material", "SelectionList": "selection",
         "ExprList": "variable", "FunctionFeatureList": "func", "CoordsysList": "coordSystem",
         "CplList": "cpl", "ProbeFeatureList": "probe", "MeshList": "mesh",
         "MultiphysicsCouplingList": "multiphysics"}

#: Settings of a feature that have another default in the program than in the importer, which goes by the Java
#: files: those always say it.
LEFT = {"WorkPlane": {"unite": False}, "Polygon": {"source": "vectors"}, "Copy": {"keep": False},
        "Revolve": {"angtype": "specang"}, "ModeAnalysis": {"shiftactive": False},
        "BoundaryModeAnalysis": {"shiftactive": False}}
#: Settings of an instance of a part: the list with the names, and that with the values.
PAIRS = {"inputname": "inputexpr", "seltagdom": "selcontributetodom", "seltagbnd": "selcontributetobnd"}


class MphError(ValueError):
    """A file that cannot be read. The message says why, and what helps."""


def grow(path, study: int = 1) -> tuple:
    """What :func:`openem.migrate.tree.grow` gives for a list of calls: the tree, how many studies it has, and
    the states of its geometry, of which there is one."""
    name = os.path.basename(path)
    try:
        with zipfile.ZipFile(path) as archive:
            root, title = _opened(archive, name)
            model = _model(root, lambda member: _member(archive, member, name))
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError) as e:
        raise MphError(f"{name} is not a whole .mph file: {e}") from None
    model.label = title or str(root.get("name", ""))
    studies = list(model.all("study"))
    if studies and study <= len(studies):
        model.solved = studies[study - 1]                    # 0: the last one
    geometries = [{"": model.all("geom"), **{t: c.all("geom") for t, c in model.all("component").items()}}]
    return model, len(studies), geometries


# -- the archive ----------------------------------------------------------------------------------


def text(path) -> str:
    """The model in the file as the text that it is written in, to look for names."""
    name = os.path.basename(path)
    try:
        with zipfile.ZipFile(path) as archive:
            return _member(archive, MODEL, name).decode("utf-8", "replace")
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError) as e:
        raise MphError(f"{name} is not a whole .mph file: {e}") from None


def _member(archive: zipfile.ZipFile, member: str, name: str) -> bytes:
    """One member, if it stays within the limits."""
    try:
        info = archive.getinfo(member)
    except KeyError:
        raise MphError(f"{name} names {member!r}, which is not in it") from None
    if info.flag_bits & 1:
        raise MphError(f"{name} is encrypted: open it in COMSOL with its password and save it without one")
    if info.file_size > BYTES or info.file_size > RATIO * max(info.compress_size, 1):
        raise MphError(f"{member} in {name} unpacks to {info.file_size} bytes from {info.compress_size}, "
                       "which is beyond what is read")
    with archive.open(info) as f:
        data = f.read(info.file_size + 1)
    if len(data) != info.file_size:
        raise MphError(f"{member} in {name} does not have the size that the archive gives")
    return data


def _opened(archive: zipfile.ZipFile, name: str) -> tuple:
    """The XML of the model and its title."""
    members = archive.namelist()
    if len(members) > MEMBERS:
        raise MphError(f"{name} has {len(members)} members, and no more than {MEMBERS} are read")
    about = _xml(_member(archive, ABOUT, name), f"{ABOUT} in {name}") if ABOUT in members else Element("none")
    if about.get("passwordProtection", "off") != "off":
        raise MphError(f"{name} is protected by a password: open it in COMSOL with it and save it without "
                       "one")
    root = _xml(_member(archive, MODEL, name), f"{MODEL} in {name}") if MODEL in members else Element("none")
    if root.tag != "Model" or root.find("ModelNodeList") is None:
        by = _member(archive, VERSION, name).decode("utf-8", "replace") if VERSION in members else ""
        raise MphError(f"{name}" + (f", saved by {by.split(':')[-1].strip()[:40]}," if by else "")
                       + " does not hold its model in the form that is known, that of COMSOL 6.3 and later. "
                       'Save it with such a version, or as a "Model File for Java"')
    return root, about.get("title", "")


def _xml(data: bytes, name: str) -> Element:
    """A tree of elements without those of ``UNREAD``. A document type or entities are refused: they are how
    a small file grows without end, and COMSOL writes none."""
    parser, out = expat.ParserCreate(), TreeBuilder()
    depth = count = skipped = 0

    def refuse(*_):
        raise MphError(f"{name} has a document type or entities, which are not read")

    def start(tag, attributes):
        nonlocal depth, count, skipped
        depth, count = depth + 1, count + 1
        if depth > DEPTH or count > ELEMENTS:
            raise MphError(f"{name} has more elements, or deeper ones, than are read")
        if skipped or tag in UNREAD:
            skipped += 1
        else:
            out.start(tag, attributes)

    def end(tag):
        nonlocal depth, skipped
        depth -= 1
        if skipped:
            skipped -= 1
        else:
            out.end(tag)

    def text(data):
        if not skipped:
            out.data(data)

    parser.StartDoctypeDeclHandler = parser.EntityDeclHandler = refuse
    parser.StartElementHandler, parser.EndElementHandler, parser.CharacterDataHandler = start, end, text
    parser.buffer_text = True
    try:
        parser.Parse(data, True)
    except expat.ExpatError as e:
        raise MphError(f"{name} cannot be read: {e}") from None
    return out.close()


# -- texts ----------------------------------------------------------------------------------------

#: An entry of a list. Inside it a comma and a bar have a backslash before them, and a quote stands as it is.
_ENTRY = re.compile(r"'((?:\\[,|]|[^,|])*)'(?=[,|]|$)|([^',|]*)", re.S)


def _row(text: str, at: int) -> tuple:
    """``n,'a','b'``: the entries of a list, and where it ends. A list that is not set has the number -1."""
    if text.startswith("-1", at):
        return [], at + 2
    number = re.compile(r"\d+").match(text, at)
    if not number:
        raise MphError(f"the value {text[:60]!r} does not have the form that is known")
    out, at = [], number.end()
    for _ in range(int(number[0])):
        entry = _ENTRY.match(text, at + 1) if text[at:at + 1] == "," else None
        if not entry:
            raise MphError(f"the value {text[:60]!r} does not have as many entries as it says")
        quoted, plain = entry.groups()
        out.append(plain if quoted is None else re.sub(r"\\([,|])", r"\1", quoted))
        at = entry.end()
    return out, at


def _array(text: str) -> list:
    """``n,'a','b'`` as a list."""
    out, at = _row(text, 0)
    if at != len(text):
        raise MphError(f"the value {text[:60]!r} goes on behind its last entry")
    return out


def _matrix(text: str) -> list:
    """``rows|n,'a','b'|n,'c','d'`` as a list of rows."""
    number = re.match(r"\d+", text)
    if not number:
        raise MphError(f"the value {text[:60]!r} does not have the form that is known")
    rows, at = [], number.end()
    for _ in range(int(number[0])):
        if text[at:at + 1] != "|":
            raise MphError(f"the value {text[:60]!r} does not have as many rows as it says")
        row, at = _row(text, at + 1)
        rows.append(row)
    if at != len(text):
        raise MphError(f"the value {text[:60]!r} goes on behind its last row")
    return rows


def _plain(rows: list):
    """A matrix as a Java file has the same value: one entry as it is, one row or column as a list."""
    if len(rows) == 1:
        return rows[0][0] if len(rows[0]) == 1 else rows[0]
    return [row[0] for row in rows] if all(len(row) == 1 for row in rows) else rows


def _reference(path: str) -> str:
    """``/physics/emw/feature/port1`` as a Java file names it, ``emw/port1``. What belongs to a geometry has
    its own name alone."""
    parts = path.strip("/").split("/")
    return parts[-1] if parts[0] == "geom" else "/".join(parts[1::2])


def _property(p: Element):
    """The value of a ``propertyValue``, or None where nothing is set."""
    if p.get("Reference"):
        return _reference(p.get("Reference"))
    if p.get("ReferenceArray") is not None:
        return [_reference(path) for path in _array(p.get("ReferenceArray"))]
    if p.get("ValueRows"):
        return _array(p.get("ValueRows"))
    rows, one = _matrix(p.get("valueMatrix") or "0"), p.get("value")
    if one and " ".join(x for row in rows for x in row) != one:        # the matrix has what it gave once
        return {"on": True, "off": False}.get(one, one)
    return _plain(rows) if any(rows) else None


def _settings(e: Element) -> dict:
    """What is set on a feature: its parameters, and its properties but for those left as they were."""
    names = e.findtext("NodeDefaultValues")
    left = set(_array(names)) if names else set()
    out = {p.get("param"): _plain(_matrix(p.get("value"))) for p in e.findall("param") if p.get("value")}
    for p in e.findall("propertyValue"):
        value = None if p.get("name") in left else _property(p)
        if value is not None:
            out[p.get("name", "").removeprefix("p:")] = value
    return out


# -- selections -----------------------------------------------------------------------------------


def _numbers(text: str) -> list:
    """The parts that a selection names: first how many there are in the geometry, below zero if the number
    that the count begins with follows, and then theirs."""
    try:
        count, *out = map(int, text.split(","))
    except ValueError:
        raise MphError(f"the selection {text[:60]!r} does not have the form that is known") from None
    return out[1:] if count < 0 else out


def _chosen(e: Element | None) -> Chosen | None:
    """A selection by numbers, by the name of another one, or of everything."""
    if e is None or e.get("selType") in ("NONE", "GLOBAL"):
        return None
    if (named := e.findtext("named")) is not None:
        return Chosen(named=_reference(named))
    flags, explicit = int(e.get("flags") or 0), e.find("explicit")
    if explicit is None:
        return None
    dimension = int(explicit.get("dim")) if explicit.get("dim") else None
    if explicit.get("entities") is None:
        return Chosen(every=bool(flags & ALL), voids=bool(flags & VOIDS), dimension=dimension)
    found = _numbers(explicit.get("entities"))
    return Chosen([i for i in found if i > 0], dimension=dimension, voids=any(i <= 0 for i in found))


def _of_objects(e: Element) -> Chosen:
    """A selection that a feature of the geometry works on: objects, or parts of them by number."""
    out = Chosen()
    base = e.find("base")
    if base is not None and base.get("dim"):
        out.dimension = int(base.get("dim"))
    if (named := e.findtext("named")) is not None:
        out.named = _reference(named)
    for o in e.findall("object"):
        out.items.append((o.get("geom") or o.get("feature") or "").rsplit("/", 1)[-1])
        if o.get("entities"):
            out.items += _numbers(o.get("entities"))
    return out


# -- features -------------------------------------------------------------------------------------


def _items(e: Element, name: str) -> list:
    """What is in a list of this name."""
    return [x for x in e.findall(f"{name}/*") if x.get("tag")]


def _feature(e: Element, kind: str, below: str = "") -> Node:
    """A feature with its settings and selection, and those under it in the list named ``below``. One that is
    there from the start has no type in a Java file, and none here."""
    first = e.findtext("default") == "true"
    out = Node(kind, e.get("tag", ""), "" if first else e.get("op", ""), label=e.get("name", ""),
               active="DISABLED" not in (e.findtext("entityFlags") or ""),
               settings=LEFT.get(e.get("op"), {}) | _settings(e))
    chosen = _chosen(e.find("selection"))
    if chosen is not None and not (first and chosen.every):
        out.selections[""] = chosen
    for x in e.findall("extraSelections"):                   # such as the side that a wave comes from
        out.selections[x.findtext("selectionName") or "more"] = _chosen(x)
    for x in _items(e, below) if below else ():
        out.all("feature")[x.get("tag")] = _feature(x, "feature", below)
    return out


def _physics(e: Element) -> Node:
    out = _feature(e, "physics", "PhysicsFeatureList")
    if (chosen := out.selections.get("")) and chosen.every:
        del out.selections[""]                               # as long as nobody chooses domains
    for p in _items(e, "PhysicsPropList"):
        out.all("prop")[p.get("tag")] = _feature(p, "prop")
    return out


def _material(e: Element) -> Node:
    out = _feature(e, "material", "MaterialList")
    for g in _items(e, "MaterialModelList"):
        group = out.all("propertyGroup")[g.get("tag")] = _feature(g, "propertyGroup")
        for f in _items(g, "FunctionFeatureList"):
            group.all("func")[f.get("tag")] = _feature(f, "func")
    return out


def _selection(e: Element) -> Node:
    """Whatever the rule of a selection is, the file has what it found in the geometry in the file. The rule
    stays beside it for another geometry: None is that of what a step of the geometry made."""
    out = Node("selection", e.get("tag", ""), "Explicit", label=e.get("name", ""))
    out.selections[""] = _chosen(e.find("outputSelection")) or Chosen()
    if e.get("op") not in ("Explicit", "ExplicitDerived"):
        out.extra.append(("rule", [None if e.get("op") == "FromSequence" else _feature(e, "selection")]))
    return out


def _variables(e: Element) -> Node:
    out = _feature(e, "variable")
    out.settings = {x.get("name"): x.get("expr", "") for x in e.findall("expressions")}
    return out


def _geometry(e: Element, member) -> Node:
    """A geometry with its steps and what they left, if COMSOL has built it and holds it in its own form. What
    it holds in that of another kernel is drawn again from the steps, as for a Java file."""
    out = Node("geom", e.get("tag", ""), dimension=int(e.findtext("sdim") or 3), label=e.get("name", ""))
    out.extra = [("lengthUnit", [e.findtext("lengthUnit") or "m"]),
                 ("angularUnit", [e.findtext("angularUnit") or "deg"])]
    if e.findtext("axisymmetric") == "true":
        out.extra.append(("axisymmetric", [True]))
    for p in e.findall("ModelParam"):                        # those of a part
        out.all(p.get("tag"))["default"] = Node(p.get("tag"), "default", settings={
            x.get("name"): x.get("expr", "") for x in p.findall("expressions")})
    _steps(e, out)
    native = e.find("GeomNative")
    file = native.find("geom") if native is not None else None
    some = file is not None and re.search("[1-9]", native.findtext("numEntities") or "")
    if some and file.get("class") == "GEOMETRY":
        held = Held(file.get("resource", ""), member(file.get("resource", "")))
        out.extra.append(("finished", [held, e.findtext("finGeomBuilt") == "true"]))
    return out


def _steps(e: Element, out: Node) -> None:
    """The features of a geometry or of the plane of a work plane."""
    for f in _items(e, "GeomFeatureList"):
        node = out.all("feature")[f.get("tag")] = _feature(f, "feature")
        for p in f.findall("propertyValue"):
            if (s := p.find("Selection")) is not None and (chosen := _of_objects(s)):
                node.selections[p.get("name", "").removeprefix("p:")] = chosen
        node.settings.pop("inputvalue", None)                # what the expressions of a part gave once
        for names, values in PAIRS.items():
            if values in node.settings:                      # a list here, and entries by name in a Java file
                rows = (v if isinstance(v, list) else [v] for v in (node.get(names, []), node.get(values)))
                node.settings[values] = dict(zip(*rows))
        # the numbers that COMSOL built it with, the names of its other settings, and whether it changed since
        changed = f.findtext("status") == "EDITED" or f.findtext("buildStatus") != "BUILT"
        others = [n.removeprefix("p:") for n in _array(f.findtext("NodeDefaultValues") or "0")]
        node.extra.append(("built", [f.findtext("key") or "", others, changed]))
        for plane in f.findall("GeomSequence"):
            inner = node.all("plane")[""] = Node("plane", node.tag, "WorkPlane")
            _steps(plane, inner)


def _study(e: Element) -> Node:
    out = _feature(e, "study", "StudyFeatureList")
    for f in out.all("feature").values():
        on = f.settings.pop("activate", [])                  # a list of what to solve for: name, on or off
        f.extra = [("setSolveFor", [f"/physics/{tag}", state == "on"])
                   for tag, state in zip(on[::2], on[1::2]) if ":" not in tag]
    return out


def _model(root: Element, member) -> Node:
    """The whole tree. ``member`` gives the bytes of a file in the archive."""
    model = Node("model")
    for e in _items(root, "ModelNodeList"):
        model.all("component")[e.get("tag")] = Node("component", e.get("tag", ""))
    parameters = {x.get("name"): x.get("expr", "") for x in root.findall("ModelParam/expressions")}
    model.all("param")["default"] = Node("param", "default", settings=parameters)

    components = model.all("component")

    def put(name: str, e: Element, node: Node) -> None:
        """Into the component that the element names itself, or whose geometry it is about."""
        owner = _reference(e.findtext("storedParent") or "")
        if owner not in components and (geom := _reference(e.findtext("geom") or "")):
            owner = next((t for t, c in components.items() if geom in c.all("geom")), "")
        components.get(owner, model).all(name)[node.tag] = node

    for e in _items(root, "GeomList"):
        put("geom", e, _geometry(e, member))
    make = {"physics": _physics, "material": _material, "selection": _selection, "variable": _variables}
    for of, name in LISTS.items():
        for e in _items(root, of):
            put(name, e, make[name](e) if name in make else _feature(e, name))
    for e in _items(root, "StudyList"):
        model.all("study")[e.get("tag")] = _study(e)
    return model
