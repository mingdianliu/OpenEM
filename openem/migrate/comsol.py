# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""COMSOL Multiphysics models, saved as "Model File for Java", as OpenEM descriptions.

The file is read as data and never run: :mod:`openem.migrate.java` lists its calls, :mod:`openem.migrate.tree`
keeps what they leave, :mod:`openem.migrate.comsol_geometry` draws the geometry, and
:mod:`openem.migrate.comsol_selections` finds the parts that are named by number. :class:`_Model` here turns
physics, materials and studies into a description."""

from __future__ import annotations

import cmath
import math

import numpy as np

from . import bodies
from .comsol_geometry import GeometryError, building, listed
from .comsol_selections import SelectionError, Selections
from .expressions import ExpressionError, Names, Value
from .java import calls
from .report import NotSupported, Report
from .solids import SolidsError
from .tree import Node, grow

#: The physics that solves Maxwell's equations for the full field at one frequency after another.
WAVES = ("ElectromagneticWaves", "ElectromagneticWavesFrequencyDomain")
#: The same equations in time. Such a model has no frequencies of its own: whoever reads it gives the band.
IN_TIME = ("TransientElectromagneticWaves",)
#: A conductivity from which a material is a metal to OpenEM, in S/m.
METAL = 1e4
#: The units that a description can have, by their names in COMSOL.
UNITS = {
    "nm": "nm",
    "um": "um",
    "µm": "um",
    "μm": "um",
    "mm": "mm",
    "cm": "cm",
    "m": "m",
    "mil": "mil",
    "in": "in",
}
C0 = 299_792_458.0
#: More cells than this along a conductor without a thickness, and it is not turned into a body.
WALL_CELLS = 1000
#: What a mesh gets to begin with.
CELLS_PER_WAVELENGTH = 20
CELLS_ACROSS = 4
#: The gap behind a coaxial port, as a part of the space between its conductors, and the wall behind it.
PORT_GAP = 0.35
SIDES = ("x-", "x+", "y-", "y+", "z-", "z+")


class ComsolError(ValueError):
    """A model that cannot be turned into a description. The message says what is in the way."""


def read(path, study: int = 1, partial: bool = False, band=None, numbers=None) -> tuple:
    """``(description, report)`` of a COMSOL model as it is when its study number ``study`` is solved.
    ``band``: the lowest and the highest frequency in Hz and how many there are, in place of those of the
    study. ``numbers``: the file that ``comsol_numbers.java`` wrote in COMSOL."""
    with open(path, encoding="utf-8", errors="replace") as f:
        model, solved, geometries = grow(calls(f.read()), study)
    if study > max(solved, 1):
        raise ComsolError(f"the file solves {solved} times, and study {study} was asked for")
    report = Report()
    components = list(model.all("component").values())
    spaces = [(c, g) for c in components for g in c.all("geom").values()]
    solid = [(c, g) for c, g in spaces if g.dimension == 3]
    if not solid:
        flat = ", ".join(sorted({f"{g.dimension}D" for _, g in spaces})) or "no geometry"
        raise NotImplementedError(
            f"only three-dimensional models can be taken over, and this one has {flat}: draw "
            "it in three dimensions, thin and between two walls where it is a plane model"
        )
    if len(solid) > 1:
        raise NotImplementedError("the model has more than one three-dimensional component")
    component, geom = solid[0]
    out = _Model(model, component, geom, geometries, report, band, numbers).description()
    if report.missing and not partial:
        raise NotSupported(report)
    return out, report


def _table(rows, method: str):
    """A function through the points of a table, for the Interpolation functions of a model."""
    x, y = np.array(rows, float).T
    order = np.argsort(x)
    x, y = x[order], y[order]
    if len(x) < 2:
        raise ExpressionError("a table with one row")

    def at(v: Value) -> Value:
        t = v.number
        if t < x[0] or t > x[-1]:
            end = 0 if t < x[0] else -1
            if method != "linear":
                return Value(float(y[end]))
            a, b = (0, 1) if end == 0 else (-2, -1)
            return Value(float(y[end] + (t - x[end]) * (y[b] - y[a]) / (x[b] - x[a])))
        return Value(float(np.interp(t, x, y)))
    return at


class _Model:
    """One component with its physics, on the way to a description."""

    def __init__(self, model: Node, component: Node, geom: Node, geometries: list, report: Report,
                 band=None, numbers=None):
        self.given, self.numbers = band, numbers
        self.model, self.component, self.geom, self.report = model, component, geom, report
        self.geometries = geometries
        self.names = Names({k: v for p in model.all("param").values() for k, v in p.settings.items()})
        for node in model.all("func").values():
            self._function(self.names, node)
        self.on, self.objects, self.materials, self.ports, self.elements = {}, [], {}, [], []
        self.monitors, self.finer, self.across, self.notes = [], {}, {}, []
        drawn = (geom.called("lengthUnit") or ["m"])[0]
        if drawn not in UNITS:
            raise ComsolError(f"the geometry is drawn in {drawn!r}; a description can have "
                              f"{', '.join(dict.fromkeys(UNITS.values()))}")
        self.unit = UNITS[drawn]

    # -- values -------------------------------------------------------------------------------

    @staticmethod
    def _function(names: Names, node: Node) -> None:
        name = str(node.get("funcname", node.tag))
        if node.type == "Interpolation" and isinstance(node.get("table"), list):
            names.functions[name] = _table([[float(c) for c in row] for row in node.get("table")],
                                           node.get("extrap", "const"))
        elif node.type == "Analytic" and "expr" in node.settings:
            args = node.get("args", ["x"])
            args = [args] if isinstance(args, str) else args

            def call(*values, text=node.get("expr"), inner=names):
                if len(values) != len(args):
                    raise TypeError
                own = Names(inner.texts, inner.functions, constants=inner.constants)
                own.texts.update(zip(args, values))
                return own(text)
            names.functions[name] = call

    def at(self, freq: float, **more) -> Names:
        """The names of the model at a frequency."""
        f = f"{freq!r}[Hz]"
        return self.names.within("1", freq=f, lambda0=f"c_const/({f})", **more)

    # -- the whole ----------------------------------------------------------------------------

    def description(self) -> dict:
        known = WAVES + (IN_TIME if self.given else ())
        waves = [p for p in self.component.all("physics").values() if p.active and p.type in known]
        for p in self.component.all("physics").values():
            what = f"physics {p.name}"
            if not p.active:
                self.report.left_out(what, "it is switched off")
            elif p.type in IN_TIME and p not in waves:
                self.report.refused(
                    what,
                    "a wave in time says nothing about the frequencies: give the band (band=, or --band)",
                )
            elif p not in waves:
                self.report.refused(what, f"{p.type} is not an electromagnetic wave in the full field")
        if not waves:
            raise (
                NotSupported(self.report) if self.report.missing else ComsolError("the model has no physics")
            )
        if len(waves) > 1:
            raise NotImplementedError("the model solves for more than one electromagnetic wave")
        self.physics = waves[0]
        self.band = self._band()
        self.middle = (self.band["min"] + self.band["max"]) / 2 * 1e9
        try:
            with building(self.geom, self.model, self.names) as (built, solids):
                self.built, self.solids, self.shape = built, solids, built.shape
                self._listed()
                self.chosen = Selections(built, self.component, self.names)
                self._geometry_told()
                self._domains()
                self._faces()
                self._space()
                self._sides()
                self._write()
                return self._whole()
        except (GeometryError, SelectionError, ExpressionError, SolidsError) as e:
            if not self.report.missing:
                raise ComsolError(str(e)) from None
            self.report.refused("the rest was not read", str(e))
            raise NotSupported(self.report) from None

    def _whole(self) -> dict:
        low, high = self.low, self.high
        out = {"title": self.model.label or self.component.label or "from COMSOL", "unit": self.unit,
               "frequency": {**self.band, "unit": "GHz"}, "materials": self.materials}
        if self.background != "air":
            out["background"] = self.background
        out["objects"] = self.objects
        if self.ports:
            out["ports"] = self.ports
            out["drive"] = self.driven or [p["name"] for p in self.ports[:1]]
        if self.elements:
            out["elements"] = self.elements
        if self.monitors:
            out["monitors"] = self.monitors
        out["domain"] = {"center": _clean((low + high) / 2), "size": _clean(high - low)}
        out["boundaries"] = {a: [self.sides[2 * i], self.sides[2 * i + 1]] for i, a in enumerate("xyz")}
        mesh = {"cells_per_wavelength": CELLS_PER_WAVELENGTH}
        if self.across:
            mesh["min_cells"] = self.across
        if self.finer:
            mesh["max_step"] = self.finer
        if any(o["shape"] in ("cylinder", "sphere", "mesh", "polygon") and self._metal(o["material"])
               and bodies_thick(o) for o in self.objects):
            mesh["conformal"] = True
        out["mesh"] = mesh
        self.report.remark(
            "the mesh is a first guess: the settings of a mesh of tetrahedra say nothing about a grid. "
            "Refine it until the result stays"
        )
        if self.chosen.by_number and self.numbers is None:
            self.report.remark(
                "faces and domains are named by number in the file. OpenEM finds them by a rule of its "
                "own for COMSOL's numbers, which is not COMSOL's word: check the middle and the size "
                "given with every selection"
            )
        return out

    # -- studies ------------------------------------------------------------------------------

    def _band(self) -> dict:
        """The frequencies of the last study that has any, in GHz, or those that were given."""
        found = None
        if self.given:
            low, high, points = (*self.given, 101)[:3]
            if not 0 < low <= high:
                raise ComsolError(f"the band from {low:g} Hz to {high:g} Hz is not one")
            for st in self.model.all("study").values():
                self.report.left_out(f"study {st.name}", "the frequencies were given by hand")
            return {
                "min": _round(low / 1e9),
                "max": _round(high / 1e9),
                "points": int(points) if high > low else 1,
            }
        for st in self.model.all("study").values():
            for f in st.features():
                what = f"study {st.tag}, {f.name}"
                if f.type in ("Frequency", "Wavelength") and f.get("plist") is not None:
                    found = (f, what)
                elif f.type == "Parametric":
                    self.report.changed(
                        what,
                        f"no sweep over {', '.join(map(str, _list(f.get('pname', []))))}: the "
                        "description has the values of the parameter list",
                    )
                elif f.type in ("BoundaryModeAnalysis", "TEMBoundaryModeAnalysis"):
                    self.report.converted(what, "OpenEM works out the modes of a wave port itself")
                elif f.type == "FreqToTimeFFT":
                    self.report.left_out(what, "it turns the result over the frequencies into one over time")
                elif f.type not in ("Frequency", "Wavelength"):
                    self.report.refused(what, f"a study of the type {f.type}")
        if found is None:
            raise NotSupported(self.report) if self.report.missing else ComsolError(
                "the file does not say the frequencies of its study: give the band (band=, or --band)")
        f, what = found
        # numbers without a unit are in GHz unless the file says otherwise, as the pages of COMSOL's models
        # have it
        unit = f.get("punit", "GHz" if f.type == "Frequency" else None)
        values = self.names.within("1", freq="1[Hz]").list(f.get("plist"))
        if unit is None and not all(any(v.dim) for v in values):
            raise ComsolError(
                f"{what}: its wavelengths are numbers without a unit: give the band (band=, or --band)"
            )
        if f.type == "Wavelength":
            at = sorted(C0 / (v.to("m") if any(v.dim) else v.number * Names()(f"1[{unit}]").to("m"))
                        for v in values)
        else:
            at = sorted(
                v.to("Hz") if any(v.dim) else v.number * Names()(f"1[{unit}]").to("Hz") for v in values
            )
        if not at or at[0] <= 0:
            raise ComsolError(
                f"{what}: the list of its frequencies is empty or has one that is not above zero"
            )
        steps = np.diff(at)
        even = len(at) < 3 or np.ptp(steps) < 1e-6 * at[-1]
        if f.type == "Frequency" and even:
            self.report.converted(what)
        else:
            self.report.changed(what, f"{len(at)} frequencies at equal steps between the same ends")
        return {"min": _round(at[0] / 1e9), "max": _round(at[-1] / 1e9), "points": len(at)}

    # -- selections ---------------------------------------------------------------------------

    def _pick(self, what: str, chosen, dimension: int, default=None) -> set:
        """A selection, and its parts in the report."""
        if (
            chosen
            and chosen.version != len(self.geometries) - 1
            and any(isinstance(i, int) for i in chosen.items)
        ):
            raise SelectionError(
                f"{what}: its numbers were set before the geometry was changed, and are not followed"
            )
        try:
            found = self.chosen.of(chosen, dimension, default)
        except SelectionError as e:
            raise SelectionError(f"{what}: {e}") from None
        return found

    def _told(self, dimension: int, which) -> str:
        """The middle and the size of what was picked."""
        kind = {1: "edge", 2: "face", 3: "domain"}[dimension]
        number = {int(p): n + 1 for n, p in enumerate(self.built.numbers[dimension])}
        rows = []
        for i in sorted(which, key=number.get):
            low, high = bodies.extent(self.shape, dimension, [i])
            rows.append(f"{kind} {number[i]} middle {_short((low + high) / 2)} size {_short(high - low)}")
        return "; ".join(rows) if rows else "nothing"

    def _listed(self) -> None:
        """COMSOL's own numbers, where the user has brought them."""
        if self.numbers is None:
            return
        with open(self.numbers, encoding="utf-8") as f:
            told = listed(self.shape, f.read())
        same = {d: sum(int(a) == b for a, b in zip(self.built.numbers[d], told[d])) for d in (2, 3)}
        self.built.numbers.update(told)
        self.report.remark(
            f"the numbers of faces and domains are COMSOL's own, from {self.numbers}. OpenEM's rule "
            f"gives the same for {same[2]} of {len(told[2])} faces and {same[3]} of {len(told[3])} "
            "domains"
        )

    def _geometry_told(self) -> None:
        for f in self.geom.features():
            self.report.converted(f"geometry {f.name} ({f.type})")
        for f in self.geom.all("feature").values():
            if not f.active:
                self.report.left_out(f"geometry {f.name} ({f.type})", "it is switched off")
        for note in self.built.notes:
            self.report.remark(note)
        low, high = (
            bodies.extent(self.shape, 3, range(len(self.shape.domains))) if self.shape.domains else (0, 0)
        )
        if not self.shape.domains:
            raise ComsolError("the geometry has no domain")
        self.size = float(np.max(high - low))
        self.near = bodies.SAME * self.size
        for kind, why in (("mesh", "a grid takes the place of a mesh of tetrahedra"),
                          ("cpl", "it evaluates a result"), ("probe", "it evaluates a result")):
            for n in self.component.all(kind).values():
                self.report.left_out(f"{kind} {n.name}", why)

    # -- domains ------------------------------------------------------------------------------

    def _domains(self) -> None:
        """Which domains are solved, which absorb, and what each is made of."""
        count = len(self.shape.domains)
        p = self.physics
        solved = self._pick(f"physics {p.name}", p.selections.get(""), 3, set(range(count)))
        self.layers, self.metal = set(), {}
        for c in self.component.all("coordSystem").values():
            what = f"coordinate system {c.name}"
            if c.type == "PML":
                found = self._pick(what, c.selections.get(""), 3)
                self.layers |= found
                self.report.changed(
                    what,
                    "the domain ends where this layer begins, and OpenEM's own absorber "
                    f"follows; {self._told(3, found)}",
                )
            elif c.type == "InfiniteElement":
                self.report.refused(what, "a layer of infinite elements")
        self.medium = self._media()
        for i in range(count):
            if i not in solved and i not in self.layers:
                self.metal[i] = "pec"
        self.report.converted(
            f"physics {p.name}",
            f"{p.type} on {len(solved)} of {count} domains; the others are perfect conductors"
            if len(solved) < count
            else p.type,
        )
        for i, name in list(self.medium.items()):
            if self._metal(name) and i not in self.metal:
                self.metal[i] = name
        for f in p.features("DomainPerfectElectricConductor"):
            found = self._pick(f.name, f.selections.get(""), 3)
            self.metal.update(dict.fromkeys(found, "pec"))
            self.report.converted(f"{p.tag} {f.name}", self._told(3, found))
        for i in set(range(count)) - self.layers - set(self.metal):
            if i not in self.medium:
                raise ComsolError(f"{self._told(3, [i])} has no material")

    def _metal(self, name) -> bool:
        m = self.materials.get(name, {})
        return name == "pec" or m.get("conductivity", 0.0) >= METAL

    def _media(self) -> dict:
        """The name of the material of each domain. The material that is listed last counts."""
        out, self.skins = {}, []
        nodes = [n for n in self.component.all("material").values() if n.active]
        every = set(range(len(self.shape.domains)))
        for n in nodes:
            what, chosen = f"material {n.name}", n.selections.get("")
            source = n
            if n.type == "Link":
                target = str(n.get("link", ""))             # without one: the material of the same label
                source = self.model.all("material").get(target.rsplit("/", 1)[-1]) if target else next(
                    (m for m in self.model.all("material").values() if m.label == n.label), None)
                if source is None:
                    self.report.refused(what, f"it refers to {target!r}, which is not in the file")
                    continue
            dimension = chosen.dimension if chosen and chosen.dimension is not None else 3
            if chosen and chosen.named and chosen.named in self.chosen.nodes:
                own = self.chosen.nodes[chosen.named].selections.get("")
                if chosen.dimension is None and own is not None and own.dimension is not None:
                    dimension = own.dimension
            if dimension != 3:
                self.skins.append(
                    (n, source, self._pick(what, chosen, dimension) if dimension == 2 else set())
                )
                self.report.converted(what, "for the faces that refer to it")
                continue
            found = self._pick(what, chosen, 3, every)
            used = {i for i in found - self.layers}
            if not used:
                self.report.left_out(what, "no domain is made of it")
                continue
            # a later material takes the domain over, so only what stays is worked out
            out.update(dict.fromkeys(found, (n, source)))
        names = {}
        for n, source in {id(a): (a, b) for a, b in out.values()}.values():
            mine = {i for i, (m, _) in out.items() if m is n}
            names[id(n)] = self._material(n, source, mine)
        for n in nodes:
            if n.type != "" and id(n) not in names and all(n is not m for m, _, _ in self.skins) and not any(
                    w == f"material {n.name}" for w, _, _ in self.report.entries):
                self.report.left_out(f"material {n.name}", "a later material takes all its domains")
        return {i: names[id(n)] for i, (n, _) in out.items()}

    def _properties(self, source: Node, freq: float, needed: str) -> dict:
        """Permittivity, loss and conductivity of a material at a frequency."""
        names = self.at(freq, T="293.15[K]", pA="1[atm]")
        names.functions = dict(names.functions)
        groups = source.all("propertyGroup")
        for g in groups.values():
            for f in g.all("func").values():
                self._function(names, f)
        get = lambda group, key: groups[group].get(key) if group in groups else None  # noqa: E731

        def one(group, key):
            v = get(group, key)
            return None if v is None or v == [] else self._same(names, v, f"{key} of {source.name}")

        eps, mu = one("def", "relpermittivity"), one("def", "relpermeability")
        sigma = one("def", "electricconductivity")
        index, lost = one("RefractiveIndex", "n"), one("RefractiveIndex", "ki")
        prime, tan = one("LossTangentDF", "epsilonPrim"), one("LossTangentDF", "tanDelta")
        if mu is not None and abs(mu.number - 1) > 1e-6:
            raise ExpressionError(f"a relative permeability of {mu.number:g}, and OpenEM knows only 1")
        if prime is not None and (needed == "LossTangentDF" or eps is None):
            value = complex(prime.number) * (1 - 1j * (tan.number if tan is not None else 0))
        elif index is not None and (needed == "RefractiveIndex" or eps is None):
            value = (complex(index.number) - 1j * (lost.number if lost is not None else 0)) ** 2
        elif eps is not None:
            value = complex(eps.number)
        elif sigma is not None and sigma.to("S/m") >= METAL:
            value = 1 + 0j
        else:
            raise ExpressionError("neither a permittivity nor a refractive index is given")
        if value.real < 1 or value.imag > 1e-12:
            raise ExpressionError(
                f"a relative permittivity of {value:.4g}; OpenEM's descriptions take 1 or more, with a loss"
            )
        out = {"permittivity": _round(value.real)}
        conductivity = sigma.to("S/m").real if sigma is not None and sigma.number else 0.0
        if conductivity >= METAL:
            return {"permittivity": 1.0, "conductivity": conductivity}
        if value.imag and conductivity:
            conductivity += -value.imag * 2 * math.pi * freq * 8.8541878128e-12
            return {**out, "conductivity": _round(conductivity)}
        if value.imag:
            return {**out, "loss_tangent": _round(-value.imag / value.real)}
        return {**out, "conductivity": _round(conductivity)} if conductivity else out

    @staticmethod
    def _same(names, v, what) -> Value:
        """The one number of a tensor that is the same in all directions."""
        rows = [names(t) for t in _list(v)]
        if len(rows) == 1:
            return rows[0]
        if len(rows) not in (3, 6, 9):
            raise ExpressionError(f"{what} has {len(rows)} entries")
        places = {3: (0, 1, 2), 6: (0, 2, 5), 9: (0, 4, 8)}[len(rows)]
        on = [rows[i].number for i in places]
        off = [r.number for i, r in enumerate(rows) if i not in places]
        if any(off) or max(abs(x - on[0]) for x in on) > 1e-9 * max(abs(on[0]), 1e-30):
            raise ExpressionError(f"{what} depends on the direction")
        return rows[0]

    def _material(self, n: Node, source: Node, domains) -> str:
        """Put a material into the description and give its name."""
        what = f"material {n.name}"
        needed = next(
            (
                f.get("DisplacementFieldModel")
                for f in self.physics.all("feature").values()
                if f.type in ("", "WaveEquationElectric") and f.get("DisplacementFieldModel")
            ),
            "",
        ) or ("RefractiveIndex" if self.physics.type == WAVES[1] else "RelativePermittivity")
        try:
            p = self._properties(source, self.middle, needed)
            ends = [self._properties(source, f * 1e9, needed) for f in (self.band["min"], self.band["max"])]
        except ExpressionError as e:
            self.report.refused(what, str(e))
            p, ends = {"permittivity": 1.0}, []
        name = (source.label or n.label or n.tag).strip().lower()
        name = name if name not in ("pec", "vacuum") else f"{name} {n.tag}"
        told = self._told(3, domains) if domains else ""
        if p == {"permittivity": 1.0}:
            self.report.converted(what, f"air; {told}")
            return "air"
        if name == "air" or self.materials.get(name, p) != p:
            name = f"{name} ({n.tag})"
        self.materials[name] = p
        said = ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in p.items())
        if any(abs(e.get(k, 0) - v) > 1e-6 * abs(v) for e in ends for k, v in p.items()):
            self.report.changed(
                what, f"{said}: its values at the middle of the band, for the whole band; {told}"
            )
        else:
            self.report.converted(what, f"{said}; {told}")
        return name

    # -- faces --------------------------------------------------------------------------------

    def _faces(self) -> None:
        """What lies on the faces: the condition that comes last counts."""
        near = self.chosen.near
        solved = [i for i in range(len(self.shape.domains)) if i not in self.metal and i not in self.layers]
        inside = set(solved)
        for k, d in near.items():
            mine = [i for i in d if i in inside]
            if len(mine) == 1 and not any(i in self.layers for i in d):
                self.on[k] = ("pec", None)                   # nothing said: a perfect conductor
        self.fed = []
        for f in self.physics.features():
            what = f"{self.physics.tag} {f.name}"
            handle = getattr(self, f"_on_{f.type}", None)
            if f.type in ("", "DomainPerfectElectricConductor"):
                continue
            if f.type == "MixedModeSparameters":
                self.report.left_out(
                    what, "it evaluates a result: the S-parameters between single ports hold the same"
                )
                continue
            if handle is None:
                self.report.refused(what, f"a feature of the type {f.type}")
                continue
            handle(f, what)
        lost = [k for k in self.on if k not in near]
        if lost:
            self.report.left_out("conditions on faces outside all domains", self._told(2, lost))
        for p in self.physics.all("prop").values():
            if p.tag == "BackgroundField" and p.get("SolveFor") == "scatteredField":
                self.report.refused(
                    f"{self.physics.tag} {p.tag}", "a field that comes from outside the model"
                )

    def _put(self, f: Node, what: str, kind: str, told="") -> set:
        faces = self._pick(what, f.selections.get(""), 2)
        self.on.update(dict.fromkeys(faces, (kind, f)))
        if not faces:
            self.report.left_out(what, "it is on no face")
        elif told is not None:
            self.report.converted(what, "; ".join(t for t in (told, self._told(2, faces)) if t))
        return faces

    def _on_PerfectElectricConductor(self, f, what):
        self._put(f, what, "pec")

    def _on_PerfectMagneticConductor(self, f, what):
        self._put(f, what, "pmc")

    def _on_Scattering(self, f, what):
        faces = self._put(f, what, "open", None)
        if faces:
            self.report.changed(what, f"OpenEM's absorber begins there; {self._told(2, faces)}")

    def _on_SymmetryPlane(self, f, what):
        kind = str(f.get("Symmetry_type", "pmc")).lower()
        if kind in ("pmc", "pec"):
            self._put(f, what, kind)
        else:
            self.report.refused(what, f"a symmetry plane of the type {kind}")

    def _on_Impedance(self, f, what):
        self._foil(f, what, None)

    def _on_TransitionBoundaryCondition(self, f, what):
        self._foil(f, what, self.names(f.get("d", "0.01[mm]")).to(self.unit))

    def _foil(self, f, what, thick):
        """Faces of a real metal, as the surface of a body or as a foil of this thickness."""
        faces = self._pick(what, f.selections.get(""), 2)
        if not faces:
            self.report.left_out(what, "it is on no face")
            return
        source = next((s for n, s, on in reversed(self.skins) if faces <= on), None)
        try:
            if source is None:
                raise ExpressionError("its faces have no material")
            p = self._properties(source, self.middle, "")
            if p.get("conductivity", 0.0) < METAL:
                raise ExpressionError("its faces are not made of a metal")
        except ExpressionError as e:
            self.report.refused(what, str(e))
            return
        name = (source.label or source.tag).strip().lower()
        p = {"conductivity": p["conductivity"], **({"thickness": thick} if thick else {})}
        if self.materials.get(name, p) != p:
            name = f"{name} ({f.tag})"
        self.materials[name] = p
        self.on.update(dict.fromkeys(faces, ("metal", name)))
        self.report.converted(what, f"{name}; {self._told(2, faces)}")

    def _on_LumpedPort(self, f, what):
        if self._put(f, what, "port", None):
            self.fed.append((f, what))

    def _on_Port(self, f, what):
        if f.get("PortType") == "Periodic":
            self.report.refused(what, "a port for plane waves on a periodic cell")
            return
        if self._put(f, what, "wave", None):
            self.fed.append((f, what))

    def _on_LumpedElement(self, f, what):
        if self._put(f, what, "element", None):
            self.fed.append((f, what))

    def _on_FarFieldDomain(self, f, what):
        freqs = [
            _round(x) for x in np.linspace(self.band["min"], self.band["max"], min(self.band["points"], 5))
        ]
        self.monitors.append({"name": "far field", "type": "far_field", "frequencies": sorted(set(freqs))})
        self.report.converted(what, f"at {len(set(freqs))} of the frequencies")

    # -- the box around it --------------------------------------------------------------------

    def _space(self) -> None:
        """The box of the description, and what it holds beside the domains of the model."""
        shape = self.shape
        own = [i for i in range(len(shape.domains)) if i not in self.layers]
        solved = [i for i in own if i not in self.metal]
        if not solved:
            raise ComsolError("the physics is on no domain")
        self.low, self.high = bodies.extent(shape, 3, solved)
        size = float(np.prod(self.high - self.low))
        levels = bodies.Levels(np.concatenate([shape.corners, [self.low, self.high]]), self.near / 100)
        levels.put(shape)
        self.levels, rest = levels, None
        self.low, self.high = np.array(levels([self.low, self.high]))
        tags = [(3, shape.domains[i]["tag"]) for i in own]
        if abs(sum(shape.domains[i]["measure"] for i in own) - size) > 1e-9 * size:
            rest = self.solids.left_over(tags, self.low, self.high)
            levels.put(rest)
        first = len(shape.domains)
        self.cells = bodies.Cells(shape, rest)
        near = self.cells.near
        self.kind = {**{i: self.medium.get(i, "air") for i in solved}, **self.metal}
        for i in range(first, len(shape.domains)):
            around = [self.on.get(k, ("", None)) for k in shape.domains[i]["faces"]]
            layer = any(j in self.layers for k in shape.domains[i]["faces"] for j in near[k])
            if layer or any(kind == "open" for kind, _ in around):
                beside = [self.kind[j] for k in shape.domains[i]["faces"] for j in near[k] if j in self.kind
                          and j < first]
                self.kind[i] = max(set(beside), key=beside.count) if beside else "air"
            else:
                self.kind[i] = next((name for kind, name in around if kind == "metal"), "pec")
        self.solved = set(solved)

    def _sides(self) -> None:
        """What the six sides of the box are."""
        shape, near = self.shape, self.cells.near
        flush = {s: {} for s in range(6)}
        opened = False
        for k, d in near.items():
            kinds = [i for i in d if i in self.solved]
            layer = any(i in self.layers for i in d)
            what = "open" if layer and kinds else self.on.get(k, ("", None))[0]
            opened |= what == "open"
            if not kinds or len(kinds) == 2:
                continue
            low, high = bodies.extent(shape, 2, [k])
            for axis in range(3):
                for side, at in ((0, self.low[axis]), (1, self.high[axis])):
                    if abs(low[axis] - at) <= self.near and abs(high[axis] - at) <= self.near:
                        flush[2 * axis + side].setdefault(what, set()).add(k)
        self.flush, self.sides = flush, []
        for s in range(6):
            kinds = flush[s]
            at = f"the side {SIDES[s]} of the box"
            if "wave" in kinds:
                self.sides.append("pml")
                others = set(kinds) - {"wave", "pec", ""}
                if others:
                    self.report.refused(at, f"a port next to other conditions ({', '.join(sorted(others))})")
            elif "open" in kinds or not kinds and opened:
                self.sides.append("pml")
                closed = set(kinds) - {"open", ""}
                if closed:
                    self.report.changed(
                        at, "a part of it is a conductor in the model, and all of it is open here"
                    )
            elif "pmc" in kinds:
                self.sides.append("pmc")
                if set(kinds) - {"pmc", ""}:
                    self.report.changed(
                        at, "a part of it is not a magnetic wall in the model, and all of it is here"
                    )
            else:
                self.sides.append("pec")
                if "metal" in kinds:
                    self.report.changed(
                        at, "a perfect conductor, where the model has a metal: its loss is left out"
                    )

    # -- objects ------------------------------------------------------------------------------

    def _write(self) -> None:
        shape, cells, kind = self.shape, self.cells, self.kind
        volume = {}
        for i, name in kind.items():
            if not self._metal(name) and i in self.solved:
                volume[name] = volume.get(name, 0.0) + shape.domains[i]["measure"]
        self.background = max(volume, key=volume.get)
        todo = {}                                            # cell -> (object, what it covers as well)
        skinless = []
        for i, name in kind.items():
            if name != self.background:
                todo[i] = cells.body(i)
        held = {j for _, h in todo.values() for j in h} - set(todo) - self.layers
        while held:                                          # what an object covers has to follow it
            for j in held:
                todo[j] = cells.body(j)
            held = {j for _, h in todo.values() for j in h} - set(todo) - self.layers
        skinless = [i for i, (o, _) in todo.items() if o is None]
        self._skins_ready = set()
        self._skin(skinless)
        order = sorted(todo, key=lambda i: -(shape.domains[i]["measure"] + cells.volume(todo[i][1])))
        rows, over = [], {}                                  # over: the material that covers a cell so far
        for i in order:
            o, h = todo[i]
            if over.get(i) == kind[i]:                       # a part of a larger object of the same material
                continue
            over.update(dict.fromkeys(h, kind[i]))
            o = o or cells.mesh(i)
            rows.append((shape.domains[i]["measure"] + cells.volume(h), {
                "name": self._called(i), **o, "material": kind[i]}))
        walls, flat = self._conductors()
        for big, inward, o, _ in walls:                      # before the body it goes around, or after it
            big = big * (1 - 1e-9 if inward else 1 + 1e-9)
            place = next((n for n, (v, _) in enumerate(rows) if v <= big),
                         len(rows))
            rows.insert(place, (big, o))
        self.objects = self._distinct([o for _, o in rows] + flat)
        for *_, o, finer in walls:
            self.finer[o["name"]] = finer
        self._feeds()
        self._through()
        self._first_mesh()
        self.objects = [_tidy(o) for o in self.objects]

    def _skin(self, domains) -> None:
        """Triangles for the faces of these cells. Bodies beside the domains were drawn apart and have them
        too."""
        if domains:
            self.solids.skin(self.shape, domains)
            self.levels.put(self.shape)

    def _called(self, i: int) -> str:
        """A name for a domain: that of the feature of the geometry that made it, or of its material."""
        b = self.built
        if i < len(self.shape.domains) and i < self.cells.own:
            owners = [n for n, parts in b.objects.items() if (3, i) in parts]
            if len(owners) == 1:
                tag = next((t for t, made in b.tags.items() if owners[0] in made), owners[0])
                f = self.geom.all("feature").get(tag)
                if f is not None and f.label:
                    return f.label
        return self.kind[i]

    @staticmethod
    def _distinct(objects: list) -> list:
        """The same objects with names of their own."""
        count, used, out = {}, set(), []
        many = [o["name"] for o in objects]
        for o in objects:
            name = o["name"]
            if many.count(name) > 1 or name in used:
                while True:
                    count[name] = count.get(name, 0) + 1
                    if f"{name} {count[name]}" not in used and f"{name} {count[name]}" not in many:
                        break
                name = f"{name} {count[name]}"
            used.add(name)
            o["name"] = name                                 # the same dictionary: others refer to it
            out.append(o)
        return out

    def _conductors(self) -> tuple:
        """Conductors without a thickness: flat ones across an axis as sheets, all others as thin bodies."""
        shape, near, kind = self.shape, self.cells.near, self.kind
        groups, bent = {}, {}
        for k, (what, name) in self.on.items():
            if what not in ("pec", "metal") or k not in near:
                continue
            around = [i for i in near[k] if i not in self.layers]
            if not around or any(self._metal(kind[i]) for i in around if i in kind):
                continue                                     # the surface of a body of metal
            low, high = bodies.extent(shape, 2, [k])
            material = name if what == "metal" else "pec"
            axis = bodies.flat_axis(low, high, self.near)
            if axis is None:
                bent.setdefault(material, set()).add(k)
                continue
            at = float(low[axis])
            side = 0 if abs(at - self.low[axis]) <= self.near else 1 if abs(
                at - self.high[axis]) <= self.near else None
            if side is not None and self.sides[2 * axis + side] == "pec":
                continue  # the side of the box is this conductor
            key = next(
                (g for g in groups if g[0] == axis and g[2] == material and abs(g[1] - at) <= self.near),
                (axis, at, material),
            )
            groups.setdefault(key, set()).add(k)
        flat = []
        for (axis, at, material), faces in groups.items():
            for o in bodies.sheets(shape, faces, axis, self.near):
                flat.append({"name": "metal", **o, "material": material})
        walls = []
        for material, faces in bent.items():
            doms = sorted({i for k in faces for i in near[k] if i not in self.layers})
            self._skin(doms)
            for group in bodies.clusters(shape, faces):
                walls += self._wall(group, material)
        return walls, flat

    def _wall(self, group, material) -> list:
        """A curved or slanted conductor as a body: ``(the size of the domain it goes around, whether it
        grows into that, the object, its cells)``. A hollow body keeps its outside and gets its thickness
        inside. Where a field runs between it and another conductor inside, as in a cable, the inside is what
        counts, and the thickness goes to the other side."""
        shape, near = self.shape, self.cells.near
        low, high = bodies.extent(shape, 2, group)
        cell = self._wavelength() / CELLS_PER_WAVELENGTH
        thick = min(min(s for s in high - low if s > self.near) / 10, cell / 2)
        metal = {k for k, (kind, _) in self.on.items() if kind in ("pec", "metal") and k in near} | {
            k for k, d in near.items() if any(self._metal(self.kind.get(i, "")) for i in d)}
        mine = next(c for c in bodies.clusters(shape, metal) if group & c)
        ports = {k for k, (kind, _) in self.on.items() if kind in ("port", "wave") and k in near}
        others = [k for k in (metal - mine) | {k for k in ports if not self._share(k, group)} if np.all(
            np.array(shape.faces[k]["low"]) <= high + 3 * thick) and np.all(
            np.array(shape.faces[k]["high"]) >= low - 3 * thick)]
        thick = _round(min(thick, self.solids.apart(shape, group, others) / 3), 3)
        beside = {i: shape.domains[i]["measure"] + self.cells.volume(self.cells.body(i)[1])
                  for k in group for i in near[k] if i not in self.layers}
        inner = min(beside, key=beside.get)
        around = {k for k, d in near.items() if inner in d}
        inward = not around & (ports | (metal - mine))
        out = bodies.shells(shape, group, np.array(shape.domains[inner]["center"]), thick, inward)
        finer = _round(thick / max(slant for _, slant in out), 3)
        count = float((high - low).max() / finer)
        if count > WALL_CELLS:
            self.report.refused(f"a curved or slanted conductor around {_short((low + high) / 2)}",
                                "it has no thickness in the model, and as a body it could have only "
                                f"{thick:g} {self.unit}, which "
                                f"takes {count:.0f} cells along it")
            return []
        self.report.changed(
            f"the curved or slanted conductor around {_short((low + high) / 2)}",
            f"a body with a thickness of {thick:g} {self.unit}, where the model has none: on its "
            + ("inside, which keeps its outer size" if inward else
               "outside, which keeps its distance from the conductor or the port inside it")
            + f". Its cells are at most {finer:g}: with larger ones the steps of the grid leave holes in it",
        )
        return [(beside[inner], inward, {"name": "wall", **o, "material": material}, finer) for o, _ in out]

    def _share(self, k: int, group) -> bool:
        """Whether a face has an edge in common with a group of faces."""
        edges = set(self.shape.faces[k]["edges"])
        return any(edges & set(self.shape.faces[g]["edges"]) for g in group)

    # -- ports --------------------------------------------------------------------------------

    def _feeds(self) -> None:
        self.driven = []
        turn = {}                                            # port name -> which way its voltage counts
        on = [f for f, _ in self.fed if f.type in ("LumpedPort", "Port")]
        said = {f.tag: f.get("PortExcitation") for f in on}
        for n, (f, what) in enumerate(self.fed):
            faces = self._pick(what, f.selections.get(""), 2)
            told = self._told(2, faces)
            try:
                if f.type == "LumpedElement":
                    p = self._element(f, faces)
                    self.elements.append(p)
                elif f.type == "Port":
                    p = self._wave(f, faces)
                    self.ports.append(p)
                elif f.get("PortType") == "Coaxial":
                    p = self._cable(f, what, faces)
                    self.ports.append(p)
                else:
                    p = self._lumped(f, what, faces)
                    self.ports.append(p)
            except _Refused as e:
                self.report.refused(what, f"{e}; {told}")
                continue
            if f.type != "LumpedElement":
                excited = said[f.tag] or ("on" if f is on[0] else "off")
                if str(excited).lower() in ("on", "true"):
                    self.driven.append(p["name"])
                    turn[p["name"]] = f, p, self._way(f, p, faces)
            self.report.converted(what, f"{p['name']}; {told}")
        if len(self.driven) > 1:
            self._together(turn)
        strong = [name for name, (f, *_) in turn.items() if {"V0", "Pin"} & set(f.settings)]
        if strong:
            self.report.changed(
                "the strength of the sources",
                "only how strong the sources are against each other counts here: S-parameters and patterns "
                "do not depend on the rest. For fields in volts per metre scale the result to the voltage "
                f"or the power that the model gives {', '.join(strong)}",
            )

    def _way(self, f, p, faces) -> tuple:
        """How the voltage of a lumped port counts in the model: ``(what it is measured by, 1 or -1)``, with
        -1 where the description counts it the other way. An empty text stands for a direction that the file
        does not give."""
        axis = "xyz".index(p["voltage_axis"]) if "voltage_axis" in p else 0
        if f.get("PortType") == "Coaxial":
            # from the shield to the inner conductor, which lies above or below the gap
            return "cable", 1 if p["center"][axis] < bodies.extent(self.shape, 2, faces)[0][axis] else -1
        if f.get("PortType") == "UserDefined":
            return "vector", 1 if self.number(f.get("ahPort", [0, 0, 0])[axis]) > 0 else -1
        return "", 1

    def _together(self, turn: dict) -> None:
        """The voltages and phases of ports that the model excites at the same time."""
        what = "the ports that are excited together"
        names = ", ".join(self.driven)
        alone = "Without this they are driven one after the other: add their fields by hand"
        if any(f.type != "LumpedPort" for f, *_ in turn.values()):
            self.report.changed(
                what,
                f"{names} are driven one after the other, since only lumped ports can be "
                "driven in one run: add their fields with the amplitudes of the model",
            )
            return
        ways = {way for *_, (way, _) in turn.values()}
        rows = [(f.get("PortType", "Uniform"), p["voltage_axis"], *np.round(p["size"], 9))
                for f, p, _ in turn.values()]
        if len(ways) > 1 or ways == {""} and len(set(rows)) > 1:
            self.report.refused(
                what,
                f"the file does not say which way the voltages of {names} point against each other. {alone}",
            )
            return
        volts = {}
        for name, (f, _, (_, sign)) in turn.items():
            try:
                v = complex(self.names(f.get("V0", "1[V]")).number)
                angle = self.names(f.get("Thetap", "0")).to("rad")
            except ExpressionError as e:
                self.report.refused(what, f"the voltage or the phase of {name}: {e}. {alone}")
                return
            volts[name] = sign * v * cmath.exp(1j * angle)
        most = max(map(abs, volts.values()))
        if not most:
            self.report.refused(what, f"the voltages of {names} are 0. {alone}")
            return
        feeds = [{"port": name, "amplitude": _round(abs(v) / most, 9),
                  "phase": _round(math.degrees(cmath.phase(v)), 9) + 0.0}
                 for name, v in volts.items() if abs(v) > 1e-12 * most]
        self.driven = {"together": feeds} if len(feeds) > 1 else [feeds[0]["port"]]
        told = "; ".join(f"{d['port']} {d['amplitude']:g} at {d['phase']:g} degrees" for d in feeds)
        if ways == {""}:
            self.report.changed(
                what,
                f"{told}. Their voltages are taken to point the same way along "
                f"{rows[0][1]}, since the ports are copies of one another: the file does not "
                "say it, so look at the arrows that COMSOL draws on them",
            )
        else:
            self.report.converted(what, told)

    def _flat(self, faces) -> tuple:
        """The axis across flat faces, and the box around them."""
        low, high = bodies.extent(self.shape, 2, faces)
        axis = bodies.flat_axis(low, high, self.near)
        if axis is None:
            raise _Refused("its faces do not lie in one plane across x, y or z")
        return axis, low, high

    def _touching(self, faces) -> list:
        """The edges on the outline of a group of faces that lie on a conductor."""
        shape, near = self.shape, self.cells.near
        count = {}
        for k in faces:
            for e in shape.faces[k]["edges"]:
                count[e] = count.get(e, 0) + 1
        metal = set()
        for k in near:
            what = self.on.get(k, ("", None))[0]
            if k not in faces and (what in ("pec", "metal") or any(
                    self._metal(self.kind[i]) for i in near[k] if i in self.kind)):
                metal |= set(shape.faces[k]["edges"])
        return [e for e, n in count.items() if n == 1 and e in metal]

    def _between(self, faces) -> tuple:
        """``(axis, low, high)`` of a rectangle between two conductors: the axis from one to the other."""
        across, low, high = self._flat(faces)
        size = high - low
        measure = sum(self.shape.faces[k]["measure"] for k in faces)
        if abs(measure - np.prod(np.delete(size, across))) > bodies.EQUAL * measure:
            raise _Refused("it is not a rectangle")
        edges = self._touching(faces)
        fits = []
        for axis in range(3):
            if axis == across:
                continue
            length = {0: 0.0, 1: 0.0}
            other = 3 - across - axis
            for e in edges:
                p = np.array(self.shape.edges[e]["points"], float)
                if np.ptp(p[:, axis]) > self.near:
                    continue
                for side, at in ((0, low[axis]), (1, high[axis])):
                    if abs(p[0, axis] - at) <= self.near:
                        length[side] += float(np.ptp(p[:, other]))
            if min(length.values()) > 0.5 * size[other]:
                fits.append(axis)
        if not fits:
            raise _Refused("it does not lie between two conductors")
        if len(fits) == 2:
            raise _Refused(
                "conductors touch it on all four sides, so the direction of its voltage is not certain"
            )
        return fits[0], low, high

    def _resistance(self, f) -> float:
        return _round(self.names(f.get("Zref", "50[ohm]")).to("ohm"))

    def _lumped(self, f, what, faces) -> dict:
        kind = f.get("PortType", "Uniform")
        if kind == "Uniform":
            axis, low, high = self._between(faces)
        elif kind == "UserDefined":
            toward = [abs(self.number(t)) for t in f.get("ahPort", [0, 0, 0])]
            if sorted(toward)[:2] != [0, 0] or not max(toward):
                raise _Refused("the direction of its voltage is not along x, y or z")
            axis = toward.index(max(toward))
            low, high = bodies.extent(self.shape, 2, faces)
            if bodies.flat_axis(low, high, self.near) is None:
                middle, half = (low + high) / 2, (high - low) / 2 / math.sqrt(2)
                half[axis] = (high[axis] - low[axis]) / 2
                low, high = middle - half, middle + half
                filled = any(j in self.solved for k in faces for j in self.cells.near[k] if np.all(
                    np.abs(np.array(self.shape.domains[j]["center"]) - middle) < self.near))
                self.report.changed(
                    what,
                    "a strip around a gap, as a source that fills the gap"
                    + (
                        ""
                        if filled
                        else ": the model has no space inside the strip, and here the ends of the conductors "
                        "next to it act as a small capacitor beside the source"
                    ),
                )
        else:
            raise _Refused(f"a lumped port of the type {kind}")
        flush = bodies.flat_axis(low, high, self.near)
        if flush is not None and kind == "Uniform":
            for side, at in ((0, self.low[flush]), (1, self.high[flush])):
                if abs(low[flush] - at) <= self.near and self.sides[2 * flush + side] == "pec":
                    raise _Refused("it lies on the outer side of the model, which is a conductor")
        return {"name": self._port_name(f), "center": _clean((low + high) / 2), "size": _clean(high - low),
                "voltage_axis": "xyz"[axis], "impedance": self._resistance(f)}

    def number(self, text) -> float:
        return float(self.names(text).number)

    def _port_name(self, f) -> str:
        name = (
            f.label
            or f"port {sum(x.type == f.type for x, _ in self.fed[: [g for g, _ in self.fed].index(f) + 1])}"
        )
        have = [p["name"] for p in self.ports + self.elements]
        return name if name not in have else f"{name} ({f.tag})"

    def _element(self, f, faces) -> dict:
        kind = f.get("LumpedElementType", "Zelement")
        axis, low, high = self._between(faces)
        out = {"name": f.label or f.tag, "center": _clean((low + high) / 2), "size": _clean(high - low),
               "voltage_axis": "xyz"[axis]}
        if kind == "Inductor":
            return {**out, "inductance": self.names(f.get("Lelement", "1[nH]")).to("H")}
        if kind == "Capacitor":
            return {**out, "capacitance": self.names(f.get("Celement", "1[pF]")).to("F")}
        if kind in ("Zelement", "Uniform", "Impedance", "UserDefined"):
            z = self.at(self.middle)(f.get("Zelement", "50[ohm]")).to("ohm")
            if abs(complex(z).imag) > 1e-9 * abs(z):
                raise _Refused("an impedance that is not a resistance")
            return {**out, "resistance": _round(complex(z).real)}
        raise _Refused(f"a lumped element of the type {kind}")

    def _cable(self, f, what, faces) -> dict:
        """A port on the cross-section of a coaxial cable. The cable is closed behind it, with the source in
        the gap between the inner conductor and the wall."""
        axis, low, high = self._flat(faces)
        rows = sorted(bodies.loops(self.shape, faces), key=lambda p: -np.ptp(p, axis=0).max())
        across = [a for a in range(3) if a != axis]
        rings = [bodies.circle(p[:, across], self.near) for p in rows]
        if (
            len(rings) != 2
            or None in rings
            or np.linalg.norm(np.subtract(rings[0][0], rings[1][0])) > self.near
        ):
            raise _Refused("its faces are not the ring between two conductors with one middle")
        outer, inner = rings[0][1], rings[1][1]
        k = next(iter(faces))
        solved = [i for i in self.cells.near[k] if i in self.solved]
        # the filling lies on the side on which the faces around the ring go on as conductors
        edges = {e for g in faces for e in self.shape.faces[g]["edges"]}
        lean = 0.0
        for j, (kind, _) in self.on.items():
            if j not in faces and kind in ("pec", "metal") or any(
                    self._metal(self.kind.get(i, "")) for i in self.cells.near.get(j, ())):
                if edges & set(self.shape.faces[j]["edges"]):
                    lo, hi = bodies.extent(self.shape, 2, [j])
                    if hi[axis] - lo[axis] > self.near:
                        lean += (lo[axis] + hi[axis]) / 2 - low[axis]
        inside = [i for i in solved if (self.shape.domains[i]["center"][axis] - low[axis]) * lean > 0]
        if not lean or not inside:
            raise _Refused("its conductors do not go on from its face, so the cable cannot be found")
        back = -1.0 if lean > 0 else 1.0                     # away from the structure
        gap = _round(PORT_GAP * (outer - inner))
        wall, at = gap, float(low[axis])
        name = self._port_name(f)

        def along(label, start, end, radius, material):
            center = np.zeros(3)
            center[across[0]], center[across[1]] = rings[0][0]
            center[axis] = (start + end) / 2
            return {"name": f"{label} of {name}", "shape": "cylinder", "axis": "xyz"[axis], "radius": radius,
                    "length": abs(end - start), "center": center.tolist(), "material": material}

        # not the space around it
        medium = self.kind[min(inside, key=lambda i: self.shape.domains[i]["measure"])]
        self.objects += [along("end", at, at + back * (gap + wall), outer + wall, "pec"),
                         along("gap", at, at + back * gap, outer, medium)]
        pin = along("pin", at, at - back * gap, inner, "pec")
        self.objects.append(pin)
        self.finer[f"gap of {name}"] = _round(gap / 2)
        # room for the end of a cable that leaves the model
        for side, edge in ((0, self.low), (1, self.high)):
            if abs(at - edge[axis]) < 2 * (gap + wall):
                edge[axis] = at + back * 3 * (gap + wall)
        center = np.array(along("", at, at + back * gap, 1.0, "")["center"])
        size = np.zeros(3)
        size[axis] = gap
        self.report.changed(
            what,
            f"the cable is closed behind its port, and the source is in a gap of {gap:g} "
            f"{self.unit} between its inner conductor and the end",
        )
        return {"name": name, "center": _clean(center), "size": _clean(size), "voltage_axis": "xyz"[axis],
                "impedance": self._resistance(f)}

    def _wave(self, f, faces) -> dict:
        axis, low, high = self._flat(faces)
        side = 0 if abs(low[axis] - self.low[axis]) <= self.near else 1 if abs(
            low[axis] - self.high[axis]) <= self.near else None
        if side is None:
            raise _Refused("a port inside the model, and a wave port has to lie at its end")
        mode = [f.get(k) for k in ("PortModeNumber", "RectModeNumber", "modeNumber") if f.get(k) is not None]
        if mode and str(mode[0]) not in ("1", "10"):
            raise _Refused(f"its mode {mode[0]}")
        for k in self.flush[2 * axis + side].get("", ()):
            if k not in faces:
                raise _Refused("the side it lies on is not closed around it")
        return {"name": self._port_name(f), "type": "wave", "center": _clean((low + high) / 2),
                "size": _clean(high - low), "direction": "+-"[side], "impedance": self._resistance(f)}

    # -- the ends and the mesh ----------------------------------------------------------------

    def _through(self) -> None:
        """Objects that end at an open side go on through the absorber. Where a wave port is, the builder of
        the description sees to it."""
        for s, kind in enumerate(self.sides):
            if kind != "pml" or "wave" in self.flush[s]:
                continue
            axis, side = divmod(s, 2)
            at, more = (self.low, self.high)[side][axis], float(self.high[axis] - self.low[axis])
            for o in self.objects:
                _longer(o, axis, side, at, more, self.near)

    def _wavelength(self) -> float:
        """The shortest one in free space, in the unit of the drawing."""
        return C0 / (self.band["max"] * 1e9) / self.names.within("1")(f"1[{self.unit}]").to("m")

    def _first_mesh(self) -> None:
        """Cells across what is thin against the wavelength."""
        for o in self.objects:
            if self._metal(o["material"]) or o["shape"] == "mesh":
                continue
            lam = self._wavelength() / math.sqrt(
                self.materials.get(o["material"], {}).get("permittivity", 1.0)
            )
            size = _sizes(o)
            thin = [CELLS_ACROSS if s < CELLS_ACROSS * lam / CELLS_PER_WAVELENGTH else 0 for s in size]
            if any(thin):
                self.across[o["name"]] = thin


class _Refused(Exception):
    """A port or an element that cannot be taken over. Its message goes into the report."""


def bodies_thick(o: dict) -> bool:
    return o["shape"] in ("sphere", "mesh") or o.get("length", 0) > 0 or (
        o["shape"] == "polygon" and o["range"][1] > o["range"][0])


def _sizes(o: dict) -> list:
    if o["shape"] == "box":
        return list(o["size"])
    if o["shape"] == "sphere":
        return [2 * o["radius"]] * 3
    axis = "xyz".index(o["axis"])
    if o["shape"] == "cylinder":
        out = [2 * o["radius"]] * 3
        out[axis] = o["length"]
        return out
    out = np.ptp(np.array(o["vertices"]), axis=0).tolist()
    out.insert(axis, o["range"][1] - o["range"][0])
    return out


def _longer(o: dict, axis: int, side: int, at: float, more: float, near: float) -> None:
    """Draw an object that ends at a side of the box on by ``more``."""
    sign = 2 * side - 1
    if o["shape"] in ("box", "cylinder"):
        size = _sizes(o)
        if o["shape"] == "cylinder" and "xyz".index(o["axis"]) != axis:
            return
        if size[axis] > 0 and abs(o["center"][axis] + sign * size[axis] / 2 - at) <= near:
            o["center"][axis] += sign * more / 2
            if o["shape"] == "box":
                o["size"][axis] += more
            else:
                o["length"] += more
    elif o["shape"] == "polygon":
        along = "xyz".index(o["axis"])
        if along == axis:
            if o["range"][1] > o["range"][0] and abs(o["range"][side] - at) <= near:
                o["range"][side] += sign * more
            return
        place = axis - (axis > along)
        uv, out = o["vertices"], []
        on = [abs(p[place] - at) <= near for p in uv]
        # an outline along the side is drawn out at right angles
        for i, p in enumerate(uv):
            q = list(p)
            q[place] += sign * more
            before, after = on[i - 1], on[(i + 1) % len(uv)]
            out += (
                [p]
                if not on[i]
                else [q]
                if before and after
                else [p, q]
                if after
                else [q, p]
                if before
                else [p]
            )
        o["vertices"] = bodies.straight(out).tolist()


def _clean(v) -> list:
    return [_round(x) for x in np.asarray(v, float)]


def _round(x: float, digits: int = 12) -> float:
    """Without the last digits, which are those of the arithmetic."""
    x = float(x)
    return 0.0 if x == 0 or abs(x) < 1e-13 else float(f"{x:.{digits}g}")


def _tidy(o: dict) -> dict:
    def walk(v):
        if isinstance(v, (list, tuple, np.ndarray)):
            return [walk(x) for x in v]
        return (
            _round(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, np.integer) else v
        )
    return {k: walk(v) for k, v in o.items()}


def _short(v) -> str:
    return "(" + ", ".join(f"{0.0 if abs(x) < 1e-9 else x:.5g}" for x in v) + ")"


def _list(v) -> list:
    return list(v) if isinstance(v, (list, tuple)) else [v]
