# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Which domains and faces of a finished geometry the selections of a COMSOL model mean.

Those of a model of two dimensions name faces and edges of its drawing. They are worked out there, with every
dimension one higher so that the same rules hold, and end as the domains and faces that these became."""

from __future__ import annotations

import dataclasses
import re

import numpy as np

from .comsol_geometry import Built
from .expressions import Names
from .solids import Shape
from .tree import Chosen, Node

#: What the names that the geometry gives to its selections end with.
ENDINGS = {"dom": 3, "bnd": 2, "edg": 1, "pnt": 0}


class SelectionError(ValueError):
    """A selection that cannot be worked out. The message names it."""


def _raised(built: Built) -> Built:
    """The drawing of a lifted geometry with its corners as edges, its edges as faces and its faces as
    domains."""
    plane = built.plane
    flat, sides = plane.built, built.shape.sides()
    shape = flat.shape
    domains = [{**row, "faces": list(row["edges"])} for row in shape.faces]
    for k, made in enumerate(plane.up[2]):
        for i in plane.down(3, {j for f in made if f in sides and len(set(sides[f])) == 1 < len(sides[f])
                                for j in sides[f]}):          # an edge that floats in a face
            row = domains[i]
            row["faces"] = [e for e in row["faces"] if e != k]
            row.setdefault("within", []).append(k)
    edges = [{"corners": [i], "center": p.tolist(), "low": p.tolist(), "high": p.tolist()}
             for i, p in enumerate(shape.corners)]
    faces = [{**row, "edges": row["corners"]} for row in shape.edges]
    return dataclasses.replace(
        flat, shape=Shape(shape.corners, edges, faces, domains),
        numbers={d + 1: flat.numbers[d] for d in range(3)},
        **{of: {name: [(d + 1, i) for d, i in rows] for name, rows in getattr(flat, of).items()}
           for of in ("objects", "used")})


class Selections:
    """Selections as sets of places in the lists of :class:`openem.migrate.solids.Shape`."""

    def __init__(self, built: Built, component: Node, names: Names):
        self.plane = built.plane
        self.rise = 1 if self.plane else 0
        built = _raised(built) if self.plane else built
        self.built, self.shape, self.names = built, built.shape, names
        self.nodes, self.geom = component.all("selection"), next(iter(component.all("geom").values()), None)
        self.geom_tag = self.geom.tag if self.geom else ""
        self._open = []
        #: selections by number, for the report: how many there were
        self.by_number = 0
        self.near = self.shape.sides()
        #: how many parts of each dimension the model has; what the importer adds around them comes after
        self.count = [len(self.shape.corners), *(len(self.shape.of(d)) for d in (1, 2, 3))]

    def all(self, dimension: int) -> set:
        """Every part that has a number: those that a virtual operation ignores have none."""
        order = self.built.numbers.get(dimension, [None])
        if None in order:
            return set(range(self.count[dimension]))
        return {int(k) for one in order for k in np.atleast_1d(one)}

    def faces_of(self, domains) -> set:
        rows = [self.shape.domains[i] for i in domains]
        return {k for row in rows for k in (*row["faces"], *row.get("within", ()))}

    def outer(self) -> set:
        """The faces with a domain on one side only."""
        return {k for k, d in self.near.items() if len(d) == 1}

    def dimension(self, chosen: Chosen | None, default: int) -> int:
        """The dimension of what a selection holds, in the lists of the finished geometry."""
        given = None if chosen is None else chosen.dimension
        return default if given is None else given + self.rise

    def of(self, chosen: Chosen | None, dimension: int, default: set | None = None) -> set:
        """The places that a selection of a feature means, in the lists of this dimension."""
        if chosen is None or not chosen:
            return set(default or ())
        found = self._of(chosen, dimension) & self.all(dimension)
        if self.plane and dimension == 1:                    # of a drawing, the points that it has itself
            return found
        return {j for i in found for j in self.plane.up[dimension][i]} if self.plane else found

    def _of(self, chosen: Chosen, dimension: int) -> set:
        if chosen.every:
            return self.all(dimension)
        if chosen.named:
            return self.named(chosen.named, dimension)
        if any(not isinstance(i, int) for i in chosen.items):
            raise SelectionError(f"a selection of {chosen.items[:4]}, which are not numbers")
        return self.numbers(chosen.items, self.dimension(chosen, dimension))

    def numbers(self, items, dimension: int) -> set:
        order = self.built.numbers[dimension]
        high = max(items, default=0)
        if high > len(order):
            raise SelectionError(
                f"number {high} of dimension {dimension} where the geometry has {len(order)}: the "
                "geometry was not rebuilt as COMSOL has it"
            )
        self.by_number += bool(items)
        unsure = [i for i in items if order[i - 1] is None]
        if unsure:
            raise SelectionError(f"which part of dimension {dimension} has the number {unsure[0]} is not "
                                 "known")
        return {int(k) for i in items for k in np.atleast_1d(order[i - 1])}

    def named(self, name: str, dimension: int) -> set:
        if name in self._open:
            raise SelectionError(f"the selections {' -> '.join([*self._open, name])} refer to each other")
        self._open.append(name)
        try:
            if name in self.nodes:
                return self._node(self.nodes[name], dimension)
            if name.startswith(self.geom_tag + "_"):
                return self._from_geometry(name[len(self.geom_tag) + 1:], dimension)
            raise SelectionError(f"the selection {name!r} is not in the file")
        finally:
            self._open.pop()

    def _from_geometry(self, name: str, dimension: int) -> set:
        """What a feature of the geometry made, a group its features were added to, or one of its
        selections."""
        b = self.built
        base, _, end = name.rpartition("_")
        if end in ENDINGS and base:
            objects = b.groups.get(base, b.tags.get(base))
            if objects is not None:
                return self._objects([n for o in objects for n in b.tags.get(o, [o])], ENDINGS[end])
        feature = self.geom.all("feature").get(name) if self.geom else None
        if feature is not None and feature.type.endswith("Selection"):
            return self._node(feature, dimension, self.geom.all("feature"))
        if end in ENDINGS and base and b.labels:             # a file with the selections as COMSOL names them
            node = self.geom.all("selection").get(base, feature or self.geom.all("feature").get(base))
            number = re.search(r"\d*$", base)[0]
            plain = re.sub(r"(?<!^)(?=[A-Z])", " ", node.type).capitalize() if node is not None else base
            for label in (node.label if node is not None else "", f"{plain} {number}", base):
                if (label, ENDINGS[end]) in b.labels:
                    return set(b.labels[label, ENDINGS[end]])
        raise SelectionError(f"the selection {self.geom_tag}_{name} was made in the geometry " + (
            "in a way that is not supported" if b.tags else
            "by its steps, which a geometry from a file does not have. Export the mesh of the model with its "
            "selections (.mphtxt) and give that, or bring files for single features"))

    def _objects(self, objects, dimension: int) -> set:
        parts = [p for o in objects for p in self._last(o)]
        if dimension == 3:
            return {i for d, i in parts if d == 3}
        out = {i for d, i in parts if d == dimension}
        if dimension == 2:
            out |= self.faces_of(i for d, i in parts if d == 3)
        if dimension == 1:
            out |= {e for d, i in parts if d == 2 for e in self.shape.faces[i]["edges"]}
            out |= {e for d, i in parts if d == 3 for k in self.shape.domains[i]["faces"]
                    for e in self.shape.faces[k]["edges"]}
        return out

    def _last(self, name: str) -> list:
        """An object in the finished geometry. One that was used up later is followed to what it became."""
        b = self.built
        found = b.objects.get(name) or b.used.get(name)
        if found:
            return found
        raise SelectionError(
            f"the object {name!r} of the geometry was used up by a later step, and a selection of it "
            "is not followed"
        )

    def _node(self, node: Node, dimension: int, nodes=None) -> set:
        kind = node.type.removesuffix("Selection") or "Explicit"
        own = node.get("entitydim")
        dim = (int(own) + self.rise if own is not None
               else dimension if kind in ("Explicit", "Adjacent") else 3)
        if kind == "Explicit":
            chosen = node.selections.get("") or node.selections.get("selection")
            have = self.dimension(chosen, dimension)
            return self._as(self._of(chosen, have) if chosen else set(), have, dimension)
        inputs = [self._input(n, dim, nodes) for n in _list(node.get("input", []))]
        if kind == "Union":
            found = set().union(*inputs)
        elif kind == "Intersection":
            found = set.intersection(*inputs) if inputs else set()
        elif kind == "Complement":
            found = self.all(dim) - set().union(*inputs)
        elif kind == "Difference":
            found = set().union(*(self._input(n, dim, nodes) for n in _list(node.get("add", []))))
            found -= set().union(*(self._input(n, dim, nodes) for n in _list(node.get("subtract", []))))
        elif kind == "Adjacent":
            return self._adjacent(node, nodes)
        elif kind in ("Box", "Ball", "Cylinder"):
            found = self._inside(node, kind, dim)
        else:
            raise SelectionError(f"the selection {node.name} of the type {node.type} is not supported")
        return self._as(found, dim, dimension)

    def _input(self, name, dimension, nodes) -> set:
        if nodes is None:                                    # a selection of the component
            return self.named(name, dimension)
        if name in nodes and nodes[name].type.endswith("Selection"):
            if name in self._open:
                raise SelectionError(f"the selection {name!r} refers to itself")
            return self._node(nodes[name], dimension, nodes)
        made = self.built.groups.get(name, self.built.tags.get(name))
        if made is None:
            raise SelectionError(f"what {name!r} stands for in the geometry is not followed")
        return self._objects([n for o in made for n in self.built.tags.get(o, [o])], dimension)

    def _as(self, found: set, have: int, want: int) -> set:
        """Domains where faces are asked for: the faces around them."""
        if have == want:
            return found
        if (have, want) == (3, 2):
            return {k for k in self.faces_of(found) if sum(i in found for i in self.near.get(k, [])) == 1}
        raise SelectionError(f"a selection of dimension {have} where one of dimension {want} is needed")

    def _adjacent(self, node: Node, nodes) -> set:
        """The faces around domains: those with only one of them on a side, or also those between two."""
        if (int(node.get("entitydim", 3 - self.rise)) + self.rise,
                int(node.get("outputdim", 2 - self.rise)) + self.rise) != (3, 2):
            raise SelectionError(
                f"the selection {node.name} of what touches something other than domains is not supported"
            )
        inside = set().union(*(self._input(n, 3, nodes) for n in _list(node.get("input", []))))
        out = set()
        for k in self.faces_of(inside):
            mine = sum(i in inside for i in self.near.get(k, []))
            if mine == 1 and node.get("exterior", True) or mine == 2 and node.get("interior", False):
                out.add(k)
        return out

    def _inside(self, node: Node, kind: str, dim: int) -> set:
        unit = self.built.unit
        value = lambda key, default: self.names(node.get(key, default)).to(unit)  # noqa: E731
        size = float(np.abs(self.shape.corners).max() or 1.0)
        near = 1e-7 * size
        if kind == "Box":
            low = np.array([value(a + "min", "-inf") for a in "xyz"])
            high = np.array([value(a + "max", "inf") for a in "xyz"])
            def holds(p):
                return np.all((p >= low - near) & (p <= high + near), axis=-1)
        elif kind == "Ball":
            middle, r = np.array([value("pos" + a, 0) for a in "xyz"]), value("r", 1)
            def holds(p):
                return np.linalg.norm(p - middle, axis=-1) <= r + near
        else:
            raise SelectionError(f"the selection {node.name} by a cylinder is not supported")
        how, out = node.get("condition", "intersects"), set()
        for i in self.all(dim):
            if dim == 0:
                inside = [bool(holds(self.shape.corners[i]))]
            else:
                row = self.shape.of(dim)[i]
                inside = holds(self.shape.corners[row["corners"]]).tolist()
                lo, hi = np.array(row["low"]), np.array(row["high"])
            if how in ("inside", "allvertices"):
                good = all(inside)
                if good and dim and how == "inside":
                    box = np.array(
                        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
                    )
                    good = bool(holds(box).all()) if kind == "Box" else good
            elif how == "somevertex" or dim == 0:
                good = any(inside)
            elif kind == "Box":                              # touched: what bounds it reaches into the box
                good = bool(np.all((hi >= low - near) & (lo <= high + near)))
            else:
                good = any(inside) or bool(np.linalg.norm(np.clip(middle, lo, hi) - middle) <= r + near)
            if good:
                out.add(i)
        for one in self.built.numbers[dim]:                  # what counts as one part is in it as a whole
            if isinstance(one, tuple) and out.intersection(one):
                if how in ("inside", "allvertices") and not out.issuperset(one):
                    out.difference_update(one)
                else:
                    out.update(one)
        return out


def _list(v) -> list:
    return v if isinstance(v, list) else [v]
