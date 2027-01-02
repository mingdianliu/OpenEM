# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""COMSOL Multiphysics models, as they are saved (``.mph``) or as a "Model File for Java", as OpenEM
descriptions.

The file is read as data and never run: :mod:`openem.migrate.java` lists the calls of a Java file and
:mod:`openem.migrate.tree` keeps what they leave; :mod:`openem.migrate.mph` finds the same tree in a saved
model. :mod:`openem.migrate.comsol_geometry` draws the geometry, and
:mod:`openem.migrate.comsol_selections` finds the parts that are named by number. :class:`_Model` here turns
physics, materials and studies into a description.

A model of two dimensions becomes one of three: an axisymmetric one is turned around its axis, a plane one
gets the depth of one cell between walls that leave its field as it is."""

from __future__ import annotations

import cmath
import copy
import itertools
import json
import math
import os
import re

import numpy as np

from .. import films
from ..spec import ANGLE_MAX
from . import MOST_WORK, bodies, mph
from .comsol_geometry import BUILD_ALL, GeometryError, axisymmetric, building, listed
from .comsol_selections import SelectionError, Selections
from .expressions import ExpressionError, Names, Value, unit
from .java import calls
from .lattice import Lattice, hull
from .report import NotSupported, Report
from .solids import SolidsError
from .tree import SYMMETRY, Node, grow

#: The physics that solves Maxwell's equations at one frequency after another: for the full field, or for an
#: envelope of it, which is the full field over a phase that is given.
WAVES = ("ElectromagneticWaves", "ElectromagneticWavesFrequencyDomain", "ElectromagneticWavesBeamEnvelopes")
#: The same for bodies in space without end, which belongs to the model: with unknowns on the faces of the
#: bodies, or worked out from the wave that falls on them as if it met each face alone. OpenEM solves all of
#: them in the same way.
BOUNDARY = ("ElectromagneticWavesBoundaryElements", "ElectromagneticWavesBEM")
ASYMPTOTIC = "ElectromagneticWavesAsymptoticScattering"
#: The same equations in time. Such a model has frequencies of its own only where its study turns the result
#: into one over the frequencies. Otherwise whoever reads it gives the band.
IN_TIME = ("TransientElectromagneticWaves", "ElectromagneticWavesTimeExplicit",
           "ElectromagneticWavesTransient")
#: The band of a pulse: where its spectrum is at least this share of its largest part.
PULSE_SHARE = 0.1
#: The physics for optics: plain frequencies are in THz, and media are given by their refractive index.
OPTICAL = (*WAVES[1:], BOUNDARY[1], IN_TIME[2])
#: Their features that say what holds in a domain.
EQUATIONS = ("WaveEquationElectric", "WaveEquationBeamEnvelopes")
#: The studies over a list of frequencies. OpenEM gets the whole band from one pulse, so that the quicker ways
#: to many frequencies are the same to it.
SWEEPS = ("Frequency", "Wavelength", "Frequencymodal", "FrequencyAdaptive")
#: The step of a study that solves something: a sweep, the resonances, or the modes of a cross-section.
SOLVES = (*SWEEPS, "Eigenfrequency", "ModeAnalysis", "TimeToFreqFFT")
#: What a step of a study can leave out, by the setting that lists it.
SWITCHED_OFF = {"physics": "disabledphysics", "variable": "disabledvariables",
                "coordSystem": "disabledcoordinatesystems"}
#: The frequency with which COMSOL begins a study of radio frequencies, over frequencies or for the modes of a
#: cross-section, in Hz: a file says nothing of it where nobody changed it.
FIRST_FREQUENCY = 1e9
#: What a button in the window of a physics does to a model, where it is nothing to OpenEM: ports for
#: diffraction orders, which OpenEM counts anyway, and the surfaces of conductors, which it takes from them.
HARMLESS = ("addDiffractionOrders", "lossyFeaturesFromMaterials")
#: A study for the resonances near a frequency: the band that OpenEM looks in goes from and to these times it.
AROUND = (1 / math.sqrt(2), math.sqrt(2))
#: The same where the study asks for those above the frequency.
ABOVE = (0.95, 1.5)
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
EPS0 = 8.8541878128e-12
#: Modes of the guide of a wave port that are looked at to find the one a study means, and the difference from
#: which two effective indices belong to two modes.
MODES_NEAR, SAME_INDEX = 8, 1e-5
#: Where a study gives no index, modes are looked for near this multiple of the one that counting gives.
HIGHER = 1.5
#: More cells than this along a conductor without a thickness, and it is not turned into a body.
WALL_CELLS = 1000
#: What a mesh gets to begin with.
CELLS_PER_WAVELENGTH = 20
CELLS_ACROSS = 4
#: A far field is taken at so many frequencies at most: the pattern of an antenna, and what a body scatters.
PATTERNS, SCATTERED = 5, 8
#: Cells across a round conductor, and the most of them in one usual cell: what a wire far thinner than the
#: cells does to the field around it depends on its thickness by a logarithm alone.
CELLS_ACROSS_ROUND = 8
#: A sheet is small below this part of the wavelength in free space.
SMALL_SHEET = 0.125
#: So many times the mesh is made with what the builder asked for the time before.
MESH_ROUNDS = 5
#: A run may take at least so many periods of the step between the frequencies of the study.
RINGS = 2.0
#: With one frequency there is no such step, and a run may take so many periods: a closed box with a lossy
#: body in it can ring for several hundred.
PERIODS = 1000
#: A small model is made so many times finer all over, by the first of these numbers with which its
#: runs stay below the work that they may take. The error of a strip or a narrow gap goes down with the
#: size of the cells, and no faster.
FINER = (2.0, 1.5)
#: The gap behind a coaxial port, as a part of the space between its conductors, and the wall behind it.
PORT_GAP = 0.35
#: The rows of a table for a permittivity that changes over the band, and from which share of it on a change
#: counts: with half of that a resonance moves. For its loss it is ten times as much of itself.
TABLE_ROWS, TABLE_FROM = 21, 5e-3
#: The types of a lumped port whose faces go around a rod.
ROUND_PORTS = ("UserDefined", "Via")
SIDES = ("x-", "x+", "y-", "y+", "z-", "z+")


class ComsolError(ValueError):
    """A model that cannot be turned into a description. The message says what is in the way."""


def read(path, study: int = 1, partial: bool = False, band=None, numbers=None, shapes=None,
         work: float = MOST_WORK) -> tuple:
    """``(description, report)`` of a COMSOL model as it is when its study number ``study`` is solved.
    ``band``: the lowest and the highest frequency in Hz and how many there are, in place of those of the
    study. ``numbers``: the file that ``comsol_numbers.java`` wrote in COMSOL. ``shapes``: files with what
    features of the geometry leave, or with all of it, and ``work`` how much the runs may take for finer
    cells, as :func:`openem.migrate.read` takes them."""
    if str(path).lower().endswith(".mph"):
        done, (model, solved, geometries) = [], mph.grow(path, study)
    else:
        with open(path, encoding="utf-8", errors="replace") as f:
            done = calls(f.read())
        model, solved, geometries = grow(done, study)
    if study > max(solved, 1):
        raise ComsolError(f"the file has {solved} studies that are solved, and number {study} was asked for")
    report = Report()
    components = list(model.all("component").values())
    _leave_out(model, components, report)
    spaces = [(c, g) for c in components for g in c.all("geom").values()]
    if len(spaces) > 1:                                      # those that the study solves for
        off = _switched_off(model)
        spaces = [(c, g) for c, g in spaces if c.tag not in off and any(
            p.active and p.tag not in off for p in c.all("physics").values())] or spaces
    solid = next((rows for d in (3, 2) if (rows := [(c, g) for c, g in spaces if g.dimension == d])), [])
    if not solid:
        flat = ", ".join(sorted({f"{g.dimension}D" for _, g in spaces})) or "no geometry"
        raise NotImplementedError(
            f"only models of three or two dimensions can be taken over, and this one has {flat}"
        )
    if len(solid) > 1:
        raise NotImplementedError(
            f"the model has more than one component of {solid[0][1].dimension} dimensions"
        )
    component, geom = solid[0]
    out = _Model(model, component, geom, geometries, report, band, numbers,
                 shapes, os.path.dirname(os.path.abspath(path)), work).description()
    titles = [chain[0][1][0] for _, chain in done
              if len(chain) == 1 and chain[0][0] == "title" and chain[0][1]]
    if titles:                                               # given at the end of the file, after every study
        out["title"] = str(titles[-1])
    if report.missing and not partial:
        raise NotSupported(report)
    return out, report


def _studied(model: Node) -> Node | None:
    """The study that is solved, or the last one before it where it has no frequencies and looks for none. A
    study in time counts where there is no other."""
    able = next(filter(None, ([st for st in model.all("study").values() if st.features(*kinds)]
                              for kinds in (SOLVES, ("Transient",)))), [])
    return next((st for st in able if st.tag == model.solved), able[-1] if able else None)


def _switched_off(model: Node) -> set:
    """The tags of the physics that every step of this study leaves out."""
    study = _studied(model)
    each = [_not_solved(f) for f in study.features(*SOLVES)] if study else []
    return set.intersection(*each) if each else set()


def _not_solved(step: Node) -> set:
    """The tags of the physics that a step of a study leaves out."""
    on = {str(args[0]).rsplit("/", 1)[-1]: args[1] for name, args in step.extra
          if name in ("setSolveFor", "activate") and len(args) == 2}
    return {tag for tag, solved in on.items() if solved is False}


def _leave_out(model: Node, components: list, report: Report) -> None:
    """Switch off what every step of this study leaves out: physics, single features of them, variables and
    coordinate systems."""
    study, each = _studied(model), []
    for f in study.features(*SOLVES) if study else ():
        on = str(f.get("useadvanceddisable", "off")).lower() in ("on", "true")
        each.append({(kind, str(path)) for kind, key in SWITCHED_OFF.items() for path in _list(f.get(key, []))
                     } if on else set())
    for kind, path in sorted(set.intersection(*each)) if each else ():
        first, *below = path.split("/")
        for component in components:
            node = component.all(kind).get(first)
            for tag in below:
                node = node.all("feature").get(tag) if node is not None else None
            if node is not None and node.active:
                node.active = False
                if below:
                    report.left_out(" ".join([first, *below[:-1], node.name]), "the study switches it off")
                elif kind != "physics":                      # of physics it is told further on
                    report.left_out(f"{kind} {node.name}", "the study switches it off")


def _scatters(physics: Node, first: Node) -> bool:
    """Whether the field from outside that ``physics`` starts from is the one that ``first`` solves for."""
    return any(p.tag == "BackgroundField" and p.get("SolveFor") == "scatteredField"
               and [str(e).strip() for e in _list(p.get("Eb", []))] == [f"{first.tag}.E{a}" for a in "xyz"]
               for p in physics.all("prop").values())


def _table(rows, method: str):
    """A function through the points of a table, for the Interpolation functions of a model."""
    x, y = np.array(rows, float).T
    order = np.argsort(x)
    x, y = x[order], y[order]
    if len(x) < 2:
        raise ExpressionError("a table with one row")

    def at(t: float) -> float:
        if t < x[0] or t > x[-1]:
            end = 0 if t < x[0] else -1
            if method != "linear":
                return float(y[end])
            a, b = (0, 1) if end == 0 else (-2, -1)
            return float(y[end] + (t - x[end]) * (y[b] - y[a]) / (x[b] - x[a]))
        return float(np.interp(t, x, y))
    return at


def _rows_of_a_file(folder, name: str, function: str) -> list:
    """The two columns of numbers of a text file beside the project, which a function has its values from."""
    path = os.path.join(folder or "", name)
    if not name or not os.path.isfile(path):
        raise ExpressionError(f"the values of {function}() are in the file {name!r}, which is not beside the "
                              "project: put it there")
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [line.split("%")[0].replace(",", " ").replace(";", " ").split() for line in f]
    try:
        rows = [[float(v) for v in line] for line in lines if line]
    except ValueError:
        rows = []
    if not rows or any(len(row) != 2 for row in rows):
        raise ExpressionError(f"the values of {function}() are in the file {name!r}, which does not hold two "
                              "columns of numbers")
    return rows


class _Model:
    """One component with its physics, on the way to a description."""

    flat = turned = False                # drawn in a plane, and turned around the axis of this plane
    cross = None                         # the step of the study that looks for the modes of a cross-section
    walls = ()                           # what the two sides along z of a plane model can be
    entering = ()                        # the sides on which a field comes in: feature, name, faces, kind
    narrow = ()                          # the names of the objects whose own shape asks for finer cells
    cell = None                          # the cell of a periodic model, where it is no rectangle
    phased = ()                          # periodic conditions that give a wave vector of their own
    void = False                         # the space around the bodies, without end, belongs to the model
    beyond = None                        # what joins the model to a wave in such a space around it

    def __init__(self, model: Node, component: Node, geom: Node, geometries: list, report: Report,
                 band=None, numbers=None, shapes=None, folder=None, work: float = MOST_WORK):
        self.given, self.numbers, self.shapes, self.folder, self.work = band, numbers, shapes, folder, work
        self.model, self.component, self.geom, self.report = model, component, geom, report
        self.geometries = geometries
        self.names = Names({k: v for p in model.all("param").values() for k, v in p.settings.items()})
        for node in (*model.all("func").values(), *component.all("func").values()):
            self._function(self.names, node, folder)
        self.on, self.objects, self.materials, self.ports, self.elements = {}, [], {}, [], []
        self.monitors, self.finer, self.across, self.notes, self.built = [], {}, {}, [], None
        self.guides = {}
        self.sources, self.longer, self.outside = [], {}, None   # longer: side -> room added there
        drawn = (geom.called("lengthUnit") or ["m"])[0]
        if drawn not in UNITS:
            raise ComsolError(f"the geometry is drawn in {drawn!r}; a description can have "
                              f"{', '.join(dict.fromkeys(UNITS.values()))}")
        self.unit = UNITS[drawn]
        self.flat, self.turned = geom.dimension == 2, axisymmetric(geom)
        if self.flat and numbers:
            raise ComsolError("a list of numbers is for a model of three dimensions")

    # -- values -------------------------------------------------------------------------------

    @staticmethod
    def _function(names: Names, node: Node, folder=None) -> None:
        """Put a function of the model into the names. Its rule is one between numbers: the units that the
        file gives say in which unit an argument goes in and the result comes out. ``folder`` is where the
        file lies that a function may have its values from."""
        name = str(node.get("funcname", node.tag))
        units = [str(u) for u in _list(node.get("argunit", []))]
        given = str(next(iter(_list(node.get("fununit", []))), ""))

        def number(v: Value, n: int):
            return v.to(units[n]) if n < len(units) and units[n] else v.number

        def result(x) -> Value:
            factor, dim = unit(given or "1")
            return Value(x * factor, dim)

        if node.type == "Interpolation" and node.get("source") == "file":
            path = str(node.get("filename", "")).replace("\\", "/").rsplit("/", 1)[-1]

            def read_first(v):
                """The file is asked for only where the function is used."""
                at = _table(_rows_of_a_file(folder, path, name), node.get("extrap", "const"))
                names.functions[name] = lambda v: result(at(number(v, 0)))
                return names.functions[name](v)
            names.functions[name] = read_first
        elif node.type == "Interpolation" and isinstance(node.get("table"), list):
            at = _table([[float(c) for c in row] for row in node.get("table")], node.get("extrap", "const"))
            names.functions[name] = lambda v: result(at(number(v, 0)))
        elif node.type == "Analytic" and "expr" in node.settings:
            args = node.get("args", ["x"])
            args = [args] if isinstance(args, str) else args

            def call(*values, text=node.get("expr"), inner=names):
                if len(values) != len(args):
                    raise TypeError
                own = Names(inner.texts, inner.functions, constants=inner.constants, bare=bool(units))
                own.texts.update((a, Value(number(v, n)) if units else v)
                                 for n, (a, v) in enumerate(zip(args, values)))
                out = own(text)
                return result(out.number) if given and not any(out.dim) else out
            names.functions[name] = call
        elif node.type in SHAPES:
            shape, defaults = SHAPES[node.type]
            names.functions[name] = lambda v: result(shape(number(v, 0), **{
                k: node.get(k, d) if isinstance(d, (bool, str)) else names(node.get(k, d)).number
                for k, d in defaults.items()}))

    def at(self, freq: float, **more) -> Names:
        """The names of the model at a frequency, with the variables that it has everywhere."""
        f, tag = f"{freq!r}[Hz]", self.physics.tag
        of_wave = {"freq": f, "lambda0": f"c_const/({f})", "omega": f"2*pi*{f}", "k0": f"2*pi*{f}/c_const"}
        own = {k: v for node in self.component.all("variable").values() if node.active and not any(
            s.items or s.named for s in node.selections.values()) for k, v in node.settings.items()}
        return self.names.within("1", **{**own, **{k: of_wave[k] for k in ("freq", "lambda0")}, **{
            f"{tag}.{k}": v for k, v in of_wave.items()}, **more})

    # -- the whole ----------------------------------------------------------------------------

    def description(self) -> dict:
        study = _studied(self.model)
        self.pulse = self._pulse(study) if study is not None and not self.given else None
        timed = self.given or self.pulse or study is not None and study.features("TimeToFreqFFT")
        known = (*WAVES, *BOUNDARY, ASYMPTOTIC, *(IN_TIME if timed else ()))
        off = _switched_off(self.model)
        waves = [p for p in self.component.all("physics").values()
                 if p.active and p.tag not in off and p.type in known]
        for p in self.component.all("physics").values():
            what = f"physics {p.name}"
            if not p.active:
                self.report.left_out(what, "it is switched off")
            elif p.tag in off:
                self.report.left_out(what, "the study does not solve for it")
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
        self.physics, self.first = waves[0], None
        if len(waves) == 2 and (joined := self._joined(*waves)):
            self.physics, waves = joined, [joined]
        if len(waves) == 2:                                  # the wave of one is scattered in the other
            self.physics, self.first = next(((p, q) for p, q in (waves[::-1], waves) if _scatters(p, q)),
                                            (None, None))
        if len(waves) > 2 or self.physics is None:
            raise NotImplementedError("the model solves for more than one electromagnetic wave")
        self.band = self._band()
        self.middle = (self.band["min"] + self.band["max"]) / 2 * 1e9
        try:
            self._field()
            with building(self.geom, self.model, self.names, self.shapes, self.folder,
                          self._depth()) as (built, solids):
                self.built, self.solids, self.shape = built, solids, built.shape
                self._listed()
                if built.redrawn:
                    self._rules_again()
                self.chosen = Selections(built, self.component, self.names)
                self._geometry_told()
                self._cut()
                self._domains()
                self._faces()
                self._space()
                self._sides()
                self._write()
                return self._whole()
        except (GeometryError, SelectionError, ExpressionError, SolidsError) as e:
            told = str(e)
            if isinstance(e, SelectionError) and self.built.redrawn:
                told += (f". The geometry saved with the model is not that of its parameters and was drawn "
                         f"again from its steps. {BUILD_ALL}: a finished geometry holds what is missing here")
            if not self.report.missing:
                raise ComsolError(told) from None
            self.report.refused("the rest was not read", told)
            raise NotSupported(self.report) from None

    def _joined(self, p: Node, q: Node) -> Node | None:
        """The one of two waves that is solved in the domains, where the other goes on with it in the space
        around them. Sets ``beyond`` to what joins them."""
        for node in self.component.all("multiphysics").values():
            inner, outer = ({w.tag: w for w in (p, q)}.get(str(node.get(f"E_{end}_physics", "")))
                            for end in ("src", "dst"))
            if node.type == "ElectricFieldCoupling" and node.active and inner and outer and (
                    inner.type in WAVES and outer.type in BOUNDARY):
                chosen, what = outer.selections.get(""), f"physics {outer.name}"
                more = [f.type for f in outer.features() if f.type not in ("", "FarFieldCalculation")] + [
                    b.tag for b in outer.all("prop").values() if b.get("SolveFor") == "scatteredField"]
                if chosen is None or not chosen.voids or chosen.items or chosen.named or chosen.every or more:
                    self.report.refused(what, "a wave in the space around the model that has bodies or "
                                        f"features of its own: {', '.join(more) or 'domains'}")
                self.beyond = node
                self.report.converted(what, "the space around the model, which OpenEM's absorber stands for")
                return inner
        return None

    def _cut(self) -> None:
        """What the buttons of the physics have done to the geometry. A plane of symmetry leaves a half of it
        in COMSOL; here the whole stays, which has to look the same on both sides of the plane."""
        what = f"physics {self.physics.name}"
        for command in (c for p in self.physics.all("prop").values() for c in p.commands()):
            if command in HARMLESS:
                continue
            plane = SYMMETRY.fullmatch(command)
            if not plane:
                self.report.refused(what, f"the command {command}")
                continue
            axis = next(a for a in "XYZ" if a not in plane.groups()[1:])
            low, high = bodies.extent(self.shape, 3, range(len(self.shape.domains)))
            if abs((low + high)["XYZ".index(axis)]) > 2 * self.near:
                self.report.refused(what, f"a plane of symmetry across {axis.lower()}, and the geometry does "
                                    "not reach as far on one side of it as on the other")
            else:
                self.report.changed(what, f"all of the body is solved, and not the half on one side of the "
                                    f"plane of symmetry across {axis.lower()}")

    def _whole(self) -> dict:
        low, high = self.low, self.high
        out = {"title": self.model.label or self.component.label or "from COMSOL", "unit": self.unit,
               "frequency": {**self.band, "unit": "GHz"}, "materials": self.materials}
        if self._by_axis(self.background):
            self.report.refused(f"material {self.background}", "its permittivity depends on the direction, "
                                "and the medium around everything takes one for all directions")
        elif self.background != "air":
            out["background"] = self.background
        out["objects"] = self.objects
        if self.ports and self.cross is None:
            out["ports"] = self.ports
        if self.cross is not None:
            out["modes"] = self._asked_modes()
        elif self.rings:
            out["resonances"] = {}
            if self.ports:
                self.report.remark("the ports load the structure and are not driven: the quality factors are "
                                   "the loaded ones")
        elif self.ports:
            out["drive"] = self.driven or [p["name"] for p in self.ports[:1]]
        if self.elements:
            out["elements"] = self.elements
        if self.sources and self.cross is None:
            out["sources"] = self.sources
        if self.monitors:
            out["monitors"] = self.monitors
        out["domain"] = {"center": _clean((low + high) / 2), "size": _clean(high - low)}
        out["boundaries"] = {a: [self.sides[2 * i], self.sides[2 * i + 1]] for i, a in enumerate("xyz")}
        if phases := self._phases():
            out["boundaries"]["phase"] = phases
        mesh = {"cells_per_wavelength": CELLS_PER_WAVELENGTH}
        if self.across:
            mesh["min_cells"] = self.across
        if self.finer:
            mesh["max_step"] = self.finer
        if any(self._round_wall(i) for i in range(len(self.objects))):
            mesh["conformal"] = True
        out["mesh"] = mesh
        if self.walls == ("periodic",) and self.cross is None:
            mesh["one_cell"] = "z"
        if self.turned and self.walls:
            self._quarter(out)
        self._fine_enough(out)
        self._modes_meant(out)
        self.report.remark(
            "the mesh is a first guess: the settings of a mesh of tetrahedra say nothing about a grid. "
            "Refine it until the result stays"
        )
        if self.chosen.by_number and not self.built.told:
            self.report.remark(
                "faces and domains are named by number in the file. OpenEM finds them by a rule of its "
                "own for COMSOL's numbers, which is not COMSOL's word: check the middle and the size "
                "given with every selection"
            )
        return out

    def _phases(self) -> dict:
        """How many degrees later each cell along an axis follows the one before it, where periodic conditions
        give the wave vector between them."""
        out, metre = {}, Names()(f"1[{self.unit}]").to("m")
        for f, what in self.phased:
            wave = [[v.to("1/m") for v in self.at(ghz * 1e9).list(f.get("kFloquet", ["0"] * 3))]
                    for ghz in (self.band["min"], self.middle / 1e9, self.band["max"])]
            lies = {bodies.flat_axis(*bodies.extent(self.shape, 2, [k]), self.near)
                    for k, (_, g) in self.on.items() if g is f}
            axes = (0, 1) if None in lies else sorted(lies)
            if any(s["type"] == "plane_wave" for s in self.sources):
                self.report.refused(what, "a phase between the cells beside a plane wave, which has its own")
            elif self.cell and self.rings:
                self.report.refused(what, "resonances in a cell that is not a rectangle: the rectangle that "
                                    "repeats the same way rings at those of other wave vectors too")
            else:
                phases = {"xyz"[d]: _round(math.degrees(wave[1][d] * metre * (self.high[d] - self.low[d])), 9)
                          for d in axes}
                out.update({a: v for a, v in phases.items() if v % 360})
                self.report.converted(what, "each cell follows the one before it " + " and ".join(
                    f"along {a} by {v:g} degrees" for a, v in phases.items()))
                if not np.allclose(wave[0], wave[2], rtol=1e-6):
                    self.report.changed(what, "its wave vector changes with the frequency, and the phase is "
                                        "that of the middle of the band")
        return out

    def _asked_modes(self) -> dict:
        """What a mode analysis asks for."""
        f, out = self.cross, {"axis": "z", "number": 6}
        if str(f.get("neigsactive", "on")).lower() in ("on", "true") and f.get("neigs") is not None:
            out["number"] = int(self.names(f.get("neigs")).number.real)
        if f.get("shift") is not None and str(f.get("shiftactive", "on")).lower() in ("on", "true"):
            out["near_index"] = _round(self.at(self.middle)(f.get("shift")).number.real, 9)
        return out

    # -- two dimensions -----------------------------------------------------------------------

    def _property(self, tag: str, key: str, default):
        """A setting of the physics as a whole."""
        node = self.physics.all("prop").get(tag)
        return default if node is None else node.get(key, default)

    def _field(self) -> None:
        """Which way the field of a model of two dimensions points, and the walls that it allows in
        ``self.walls``: the kinds on the low sides of x and y for a quarter of a turned body, or the one on
        both sides of z for a plane one."""
        self.walls = ()
        if self.cross is not None and (self.turned or not self.flat):
            raise NotImplementedError("a mode analysis of a model that is not a plane cross-section")
        if not self.flat:
            return
        if self.cross is not None:
            self.walls = ("periodic",)
            return
        what, kind = f"{self.physics.tag} components", self._property("components", "components", "")
        waves = self.names(self._property("outofplanewavenumber", "mFloquet", 0)).number if self.turned else 0
        fed = self.physics.features("Port", "LumpedPort")
        if not self.turned:
            along = self.names(self._property("outofplanewavenumber", "kz", 0)).number
            if along != 0:
                raise NotImplementedError("the field of this plane model turns along z, which it cannot here")
            lit = (any(f.get("PortType") == "Periodic" or _field_of_its_own(f) for f in fed)
                   or self.physics.features("PeriodicStructure", "BackgroundField")
                   or any(str(f.get("IncidentField", "NoIncidentField")) in ("EField", "GaussianBeam")
                          for f in self.physics.features("Scattering", "MatchedBoundaryCondition")))
            if lit or kind not in ("inplane", "outofplane") or self._property(
                    "BackgroundField", "SolveFor", "") == "scatteredField":
                self.walls = ("periodic",)
                self.report.changed(what, "the model is one cell deep and repeats along z: powers are those "
                                    "of this depth")
                return
            self.walls = ("pmc",) if kind == "inplane" else ("pec",)
            self.report.changed(
                what,
                f"the model is one cell deep between {self.walls[0]} walls, which its field allows ({kind}): "
                "powers and impedances are those of this depth",
            )
            return
        if abs(waves) > 1 or waves != int(waves):
            raise NotImplementedError(f"a field with {waves:g} waves around the axis")
        cables = [f for f in fed if f.get("PortType") == "Coaxial"]
        if any(f.type == "LumpedPort" for f in fed):
            self.report.converted(what, "the whole body, turned around its axis")
        elif waves:
            self.walls = ("pec", "pmc")
            self.report.changed(
                what,
                "the field that runs once around the axis is the sum of two that stand, and one of them is "
                "taken: along x on the axis. Patterns are those of this polarization",
            )
        elif kind == "inplane" or kind != "outofplane" and cables and len(cables) == len(fed):
            self.walls = ("pmc", "pmc")
            self.report.converted(what, "the electric field lies in the planes through the axis")
        elif kind == "outofplane":
            self.walls = ("pec", "pec")
            self.report.converted(what, "the electric field runs around the axis")
        else:
            self.report.converted(what, "the whole body, turned around its axis")

    def _depth(self) -> float:
        """What a plane model gets along z: one cell of its first mesh."""
        return _round(self._wavelength() / CELLS_PER_WAVELENGTH, 3)

    def _quarter(self, out: dict) -> None:
        """Only what lies between two planes of symmetry through the axis."""
        center, size = out["domain"]["center"], out["domain"]["size"]
        for axis, wall in enumerate(self.walls):
            high = center[axis] + size[axis] / 2
            center[axis], size[axis] = _round(high / 2), _round(high)
            out["boundaries"]["xyz"[axis]][0] = wall
            for p in out.get("ports", ()):
                p["center"][axis], p["size"][axis] = _round(p["size"][axis] / 4), _round(p["size"][axis] / 2)
        for m in out.get("monitors", ()):
            m["whole"] = True
        self.report.changed(
            "the body around the axis",
            f"a quarter of it, between a {self.walls[0]} wall at x = 0 and a {self.walls[1]} wall at y = 0",
        )

    # -- studies ------------------------------------------------------------------------------

    def _band(self) -> dict:
        """The frequencies of the study that is solved, in GHz, or those that were given. Sets ``rings``:
        whether that study looks for resonances, and ``cross``: its step that looks for the modes of a
        cross-section, or None."""
        found, study = None, _studied(self.model)
        steps = study.features(*SOLVES) if study is not None else []
        timed = bool(self.pulse) or any(f.type == "TimeToFreqFFT" for f in steps)
        swept = timed or any(f.type in SWEEPS for f in steps)
        self.rings = not swept and any(f.type == "Eigenfrequency" for f in steps)
        self.cross = None if swept or self.rings or not steps else steps[-1]
        if self.given:
            low, high, points = (*self.given, 101)[:3]
            if not 0 < low <= high:
                raise ComsolError(f"the band from {low:g} Hz to {high:g} Hz is not one")
            for st in self.model.all("study").values():
                self.report.left_out(f"study {st.name}", "the frequencies were given by hand" + (
                    ", and the resonances between them are looked for" if self.rings else ""))
            return {
                "min": _round(low / 1e9),
                "max": _round(high / 1e9),
                "points": int(points) if high > low else 1,
            }
        for st in self.model.all("study").values():
            if study is not None and st is not study and st.tag != self.model.solved:
                continue
            for f in st.features():
                what = f"study {st.tag}, {f.name}"
                if f.type in SWEEPS and f.get("plist") is not None:
                    found = (f, what)
                elif f.type == "ModeAnalysis" and self.cross is None:
                    self.report.left_out(what, "another step of the study is taken")
                elif f.type == "ModeAnalysis":
                    found = (f, what)
                elif f.type == "Eigenfrequency" and any(o.type in SWEEPS for o in st.features()):
                    self.report.left_out(what, "its modes are a step of the sweep over the frequencies")
                elif f.type == "Eigenfrequency":
                    found = (f, what)
                elif f.type == "Parametric" and (by := self._frequencies_alone(f, st)) is not None:
                    self.report.converted(what, f"{by[0]} sets nothing but the frequencies, which are those "
                                          "of all its values")
                elif f.type == "Parametric":
                    self.report.changed(
                        what,
                        f"no sweep over {', '.join(map(str, _list(f.get('pname', []))))}: the "
                        "description has the values of the parameter list",
                    )
                elif f.type in ("BoundaryModeAnalysis", "TEMBoundaryModeAnalysis"):
                    self.report.converted(what, "OpenEM works out the modes of a wave port itself")
                elif f.type == "TimeToFreqFFT":
                    found = (f, what)
                elif self.pulse and f.type == "Transient":
                    self.report.changed(what, f"the frequencies at which the pulse of {self.pulse[0]} has at "
                                        f"least {PULSE_SHARE:.0%} of its largest part. Give the band (band=, "
                                        "or --band) if it is to be another one")
                    found = (f, what)
                elif timed and f.type == "Transient":
                    self.report.left_out(what, "OpenEM chooses the steps in time and the length of its run")
                elif timed and f.type == "CombineSolution":
                    self.report.converted(what, "the frequencies that it keeps")
                elif f.type == "FreqToTimeFFT":
                    self.report.left_out(what, "it turns the result over the frequencies into one over time")
                elif f.type not in SWEEPS and self.physics.tag in _not_solved(f):
                    self.report.left_out(what, "it does not solve for the electromagnetic wave")
                elif f.type not in SWEEPS:
                    self.report.refused(what, f"a study of the type {f.type}")
        begun = next((f for f in steps if f.type == "Frequency"), None)
        if found is None and begun and self.physics.type not in OPTICAL:
            what = f"study {study.tag}, {begun.name}"
            self.report.changed(what, f"the file gives no frequency for it: {FIRST_FREQUENCY / 1e9:g} GHz is "
                                "taken, with which COMSOL begins such a study. Give the band (band=, or "
                                "--band) if it is another one")
            return {"min": FIRST_FREQUENCY / 1e9, "max": FIRST_FREQUENCY / 1e9, "points": 1}
        if found is None:
            raise NotSupported(self.report) if self.report.missing else ComsolError(
                "the file does not say the frequencies of its study: give the band (band=, or --band)")
        f, what = found
        if f.type == "Eigenfrequency":
            return self._around(f, what)
        if f.type == "ModeAnalysis":
            return self._at_one(f, what)
        if f.type == "TimeToFreqFFT":
            return self._transformed(f, what, study)
        if f.type == "Transient":
            return self.pulse[1]
        # numbers without a unit are in GHz, and in THz for the optical physics, unless the file says
        # otherwise, as the pages of COMSOL's models have it
        plain = "THz" if self.physics.type in OPTICAL else "GHz"
        unit = f.get("punit", plain if f.type != "Wavelength" else None)
        by = next((by for p in study.features("Parametric") if (by := self._frequencies_alone(p, study))),
                  ("freq", ["1[Hz]"]))
        values = [v for at in by[1] for v in Names(
            {**self.names.texts, by[0]: at}, self.names.functions).within("1", freq="1[Hz]").list(
                f.get("plist"))]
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
        if f.type != "Wavelength" and even:
            self.report.converted(what)
        else:
            self.report.changed(what, f"{len(at)} frequencies at equal steps between the same ends")
        return {"min": _round(at[0] / 1e9), "max": _round(at[-1] / 1e9), "points": len(at)}

    def _pulse(self, study: Node) -> tuple | None:
        """``(name, band)`` of the one source of a study in time that says nothing of frequencies. The band is
        that of its voltage or field. Where this goes down to zero, as for a step and a bit, the band is that
        of its rate of change, which is what one line couples into another, in steps of a tenth of one over
        the length of time, from the first of them. None where there is another source, or the pulse is not
        over at the end."""
        clock, off = next(iter(study.features("Transient")), None), _switched_off(self.model)
        if clock is None or study.features("TimeToFreqFFT"):
            return None
        names = self.names.within("1", **{"x": "0", "y": "0", "z": "0", "r": "0", **self._variables()})
        pulses = []
        try:
            times = self._times(clock)
            times = np.linspace(times[0], times[-1], 2001)
            for p in self.component.all("physics").values():
                for f in p.features() if p.active and p.type in IN_TIME and p.tag not in off else ():
                    for text in (t for key in ("V0", "E0i", "E0") for t in _list(f.get(key) or [])):
                        if not f.active or "t" not in self._reached(text):
                            continue
                        over = []
                        for t in times.tolist():
                            names.set("t", f"{t!r}[s]")
                            over.append(float(names(str(text)).number))
                        pulses.append((f.name, np.array(over)))
        except (ExpressionError, ValueError, IndexError):
            return None
        if len(pulses) != 1:
            return None
        name, over = pulses[0]
        length, step, rate = times[-1] - times[0], times[1] - times[0], np.gradient(over, times)
        if not np.ptp(over) or max(abs(rate[0]), abs(rate[-1])) > 0.01 * np.abs(rate).max():
            return None
        at = np.fft.rfftfreq(16 * len(over), step)
        held = [at[v >= PULSE_SHARE * v.max()] for v in (
            np.abs(np.fft.rfft(v, 16 * len(over))) for v in (over - over[0], rate))]
        if abs(over[-1] - over[0]) < 0.01 * np.ptp(over) and held[0][0] > 1 / length:
            low, high = (float(f"{f / 1e9:.2g}") for f in held[0][[0, -1]])
            return name, {"min": low, "max": high, "points": 101}
        steps, step = round(10 * held[1][-1] * length), 1e-10 / length
        return name, {"min": _round(step), "max": _round(steps * step), "points": steps}

    def _times(self, clock: Node) -> list:
        """The moments of a study in time, in s."""
        unit = self.names(f"1[{clock.get('tunit', 's')}]").to("s")
        return [v.to("s") if any(v.dim) else v.number * unit
                for v in self.names.list(clock.get("tlist", "0"))]

    def _variables(self) -> dict:
        return {k: v for n in self.component.all("variable").values() for k, v in n.settings.items()}

    def _reached(self, text) -> set:
        """The names in a text, and those in the parameters and variables behind them."""
        known, reached, more = {**self.names.texts, **self._variables()}, set(), _words(text)
        while more:
            reached |= more
            more = {w for k in more if k in known for w in _words(known[k])} - reached
        return reached

    def _transformed(self, f: Node, what: str, study: Node) -> dict:
        """The band of a study in time whose result is turned into one over the frequencies. They are one over
        the length of time apart and go up to the highest one that it names; a step after it may leave out
        some at the ends."""
        def number(text, to: str, plain: str) -> float:
            v = self.names(text)
            return v.to(to) if any(v.dim) else v.number * self.names(f"1[{plain}]").to(to)

        clock = f.get("tunit", "s")
        length = number(f.get("fftendtime", "1"), "s", clock) - number(f.get("fftstarttime", "0"), "s", clock)
        plain = f.get("punit", "THz" if self.physics.type in OPTICAL else "GHz")
        low, high = 0.0, number(f.get("fftmaxfreq", "10"), "Hz", plain)
        for g in study.features("CombineSolution"):
            for part in str(g.get("remsolfromexprexc", "0")).split("||"):
                end = re.fullmatch(r"\s*freq\s*([<>])=?\s*(.+?)\s*", part)
                if end and end[1] == "<":
                    low = max(low, number(end[2], "Hz", "Hz"))
                elif end:
                    high = min(high, number(end[2], "Hz", "Hz"))
                elif part.strip() != "0":
                    raise ComsolError(f"study {study.tag}, {g.name}: the frequencies that it leaves out, "
                                      f"{part.strip()}, cannot be read: give the band (band=, or --band)")
        first, last = max(math.ceil(low * length - 1e-6), 1), math.floor(high * length + 1e-6)
        if not length > 0 or last < first:
            raise ComsolError(f"{what}: it leaves no frequencies: give the band (band=, or --band)")
        self.report.converted(what, "its frequencies, one over the length of time apart")
        return {"min": _round(first / length / 1e9), "max": _round(last / length / 1e9),
                "points": last - first + 1}

    def _frequencies_alone(self, sweep: Node, study: Node) -> tuple | None:
        """``(name, values)`` of the one parameter that a step of a study goes through, where it sets the
        frequencies and nothing else of the model, and one run can hold all of them; None otherwise."""
        names = [str(n) for n in _list(sweep.get("pname", []))]
        rows = [str(r) for r in _list(sweep.get("plistarr", []))]
        steps = [f for f in study.features(*SWEEPS) if f.get("plist") is not None]
        if len(names) != 1 or len(rows) != 1 or not rows[0].strip() or len(steps) != 1 or (
                not self._alike_at_all_frequencies()):
            return None
        variables = self._variables()
        reached, more = set(), {names[0]}
        while more:
            reached |= more
            more = {k for k, v in {**self.names.texts, **variables}.items() if _words(v) & reached} - reached
        if not _words(steps[0].get("plist")) & reached or any(
                _words(text) & reached for kind in ("geom", "physics", "material", "coordSystem", "func")
                for node in self.component.all(kind).values() for text in _settings(node)):
            return None
        unit = str(next(iter(_list(sweep.get("punit", []))), "") or "1")
        try:
            values = self.names.list(rows[0])
        except ExpressionError:
            return None
        return names[0], [v if any(v.dim) else Value(v.number * (u := Names()(f"1[{unit}]")).number, u.dim)
                          for v in values]

    def _alike_at_all_frequencies(self) -> bool:
        """Whether nothing in the model changes with the frequency: no medium, and no plane wave at an angle,
        which one run has at one frequency only."""
        nodes = [*self.model.all("material").values(), *self.component.all("material").values()]
        texts = [t for n in nodes for t in _settings(n)]
        tilts = [f.get(k) for f in self.physics.features() for k in ("alpha1_inc", "alpha_inc")]
        return not (
            any(w.rpartition(".")[2] in ("freq", "omega", "lambda0", "k0") for t in texts for w in _words(t))
            or any(g.startswith("DispersionModel") for n in nodes for g in n.all("propertyGroup"))
            or any(self.names(t).number for t in tilts if t is not None))

    def _at_one(self, f, what) -> dict:
        """The frequency of a mode analysis, as a band."""
        if f.get("modeFreq") is not None:
            v = self.names.within("1", freq="1[Hz]")(f.get("modeFreq"))
            freq = v.to("Hz") if any(v.dim) else v.number.real
            self.report.converted(what, f"the modes of the cross-section at {freq / 1e9:.6g} GHz")
        elif self.physics.type == "ElectromagneticWaves":
            freq = FIRST_FREQUENCY
            self.report.changed(what, f"the file gives no frequency for it: {freq / 1e9:g} GHz are taken, "
                                "with which COMSOL begins such a study. Give the band (band=, or --band) if "
                                "it is another one")
        else:
            raise ComsolError(f"{what}: the file does not say the frequency of its mode analysis: give the "
                              "band (band=, or --band)")
        return {"min": _round(freq / 1e9), "max": _round(freq / 1e9), "points": 1}

    def _around(self, f, what) -> dict:
        """The band in which the resonances of a study are looked for."""
        def hertz(key):
            v = self.names.within("1", freq="1[Hz]")(f.get(key))
            return v.to("Hz") if any(v.dim) else v.number * Names()(f"1[{f.get('eigunit', 'Hz')}]").to("Hz")

        if f.get("eigmethod") == "region":
            if f.get("eigsr") is None or f.get("eiglr") is None:
                raise ComsolError(f"{what}: the file does not say the ends of its region: give the band "
                                  "(band=, or --band)")
            low, high = hertz("eigsr"), hertz("eiglr")
            self.report.converted(what, "the resonances between the ends of its region")
        elif f.get("shift") is None:
            raise ComsolError(f"{what}: the file does not say near which frequency it looks for resonances: "
                              "give the band (band=, or --band)")
        else:
            low, high = (hertz("shift") * x for x in (ABOVE if f.get("eigwhich") == "lr" else AROUND))
            number = f.get("neigs") if f.get("neigsactive") in (True, "on", "true") else 6
            self.report.changed(
                what, f"COMSOL gives the {number} eigenfrequencies next to {f.get('shift')}, and OpenEM all "
                f"that rings from {low / 1e9:.4g} to {high / 1e9:.4g} GHz. Name a narrower band (band=, or "
                "--band) once it is known: it takes less time and finds high quality factors better",
            )
        if not 0 < low < high:
            raise ComsolError(f"{what}: the band from {low:g} Hz to {high:g} Hz is not one")
        return {"min": _round(low / 1e9), "max": _round(high / 1e9), "points": 101}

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
        if chosen and chosen.halved:
            raise SelectionError(f"{what}: its numbers count the half of the geometry that a command for a "
                                 "plane of symmetry has left")
        try:
            found = self.chosen.of(chosen, dimension, default)
        except SelectionError as e:
            raise SelectionError(f"{what}: {e}") from None
        return found

    def _told(self, dimension: int, which) -> str:
        """The middle and the size of what was picked."""
        if None in which:
            rest = set(which) - {None}
            return "; ".join([*([self._told(dimension, rest)] if rest else []), "the space around"])
        kind, built, plane = {1: "edge", 2: "face", 3: "domain"}[dimension], self.built, self.built.plane
        if plane:                                            # numbers and coordinates of the drawing
            which, dimension, built = plane.down(dimension, which), dimension - 1, plane.built
            kind = "edge" if dimension == 1 else "domain"
        number = {int(k): n + 1 for n, p in enumerate(built.numbers[dimension]) if p is not None
                  for k in np.atleast_1d(p)}
        rows = []
        for i in sorted(number.keys() & which, key=number.get):
            low, high = (v[:2] if plane else v for v in bodies.extent(built.shape, dimension, [i]))
            rows.append(f"{kind} {number[i]} middle {_short((low + high) / 2)} size {_short(high - low)}")
        return "; ".join(rows) if rows else "nothing"

    def _listed(self) -> None:
        """COMSOL's own numbers, where the user has brought them."""
        if self.numbers is None:
            return
        with open(self.numbers, encoding="utf-8") as f:
            told = listed(self.shape, f.read())
        same = {d: sum(a is not None and int(a) == b for a, b in zip(self.built.numbers[d], told[d]))
                for d in (2, 3)}
        self.built.numbers.update(told)
        self.built.told = True
        self.report.remark(
            f"the numbers of faces and domains are COMSOL's own, from {self.numbers}. OpenEM's rule "
            f"gives the same for {same[2]} of {len(told[2])} faces and {same[3]} of {len(told[3])} "
            "domains"
        )

    def _rules_again(self) -> None:
        """A saved model has what its selections found in the geometry that was saved with it. In another one
        their rules are followed again."""
        nodes = self.component.all("selection")
        for tag, (rule,) in [(t, rule) for t, n in nodes.items() if (rule := n.called("rule"))]:
            if rule is None:
                del nodes[tag]                               # what a step of the geometry made, by its name
            else:
                nodes[tag] = rule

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
        chosen = p.selections.get("")
        self.void = p.type == ASYMPTOTIC or p.type in BOUNDARY and (not chosen or chosen.voids)
        solved = set() if p.type == ASYMPTOTIC else self._pick(
            f"physics {p.name}", chosen, 3, set(range(count)))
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
        self.around = self.medium.pop(None, "air")           # the medium of the space without end
        for i in range(count):
            if i not in solved and i not in self.layers:
                self.metal[i] = "pec"
        self.report.converted(
            f"physics {p.name}",
            p.type + (" in the space around the bodies" if self.void else "") + (
                f" on {len(solved)} of {count} domains; the others are perfect conductors"
                if len(solved) < count else ""),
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

    def _variables_on(self, domains) -> dict:
        """The variables that the model has in these domains, and not everywhere."""
        out, domains = {}, {i for i in domains if i is not None}
        for node in self.component.all("variable").values():
            chosen = node.selections.get("")
            if node.active and domains and chosen and (chosen.items or chosen.named):
                try:
                    if domains <= self.chosen.of(chosen, 3, set()):
                        out.update(node.settings)
                except SelectionError:                       # variables on faces or edges
                    continue
        return out

    def _rows(self, p: dict, at) -> list | None:
        """The rows [GHz, real, imaginary] of a permittivity that changes over the band by more than the
        description ``p`` of its middle says. None where that will do, or where a table cannot say it: with
        one value for each axis, with a magnetic material and with a good conductor. ``at`` gives the
        description at a frequency."""
        def whole(p: dict, f: float, f0: float) -> complex:
            """What ``p`` stands for at ``f`` if it holds at ``f0``, for exp(-i w t)."""
            eps = complex(p["permittivity"], p.get("permittivity_imag", 0.0))
            if eps.real < 1:                                 # free charges
                rate = f0 * eps.imag / (1 - eps.real)
                return 1 - (1 - eps.real) * (f0**2 + rate**2) / (f**2 + 1j * f * rate)
            lost = p.get("conductivity", 0.0) / (2 * math.pi * f * EPS0)
            return eps + 1j * (lost + p.get("loss_tangent", 0.0) * eps.real)

        low, high = self.band["min"], self.band["max"]
        ghz = (np.geomspace if high > 4 * low else np.linspace)(low, high, TABLE_ROWS)
        ghz = [low, *(_round(x) for x in ghz[1:-1]), high]
        each = [at(x * 1e9) for x in ghz]
        if any(isinstance(q["permittivity"], list) or "permeability" in q
               or q.get("conductivity", 0.0) >= METAL for q in (p, *each)):
            return None
        rows = [(x, whole(q, x * 1e9, x * 1e9)) for x, q in zip(ghz, each)]
        for x, eps in rows:
            off = whole(p, x * 1e9, self.middle) - eps
            if abs(off.real) > TABLE_FROM * abs(eps) or abs(off.imag) > max(
                    10 * TABLE_FROM * eps.imag, 1e-5 * abs(eps)):
                break
        else:
            return None
        return [[x, _round(eps.real), _round(eps.imag)] for x, eps in rows]

    def _metal(self, name) -> bool:
        m = self.materials.get(name, {})
        return name == "pec" or m.get("conductivity", 0.0) >= METAL

    def _media(self) -> dict:
        """The name of the material of each domain, and of the space around them under None where it belongs
        to the model. The material that is listed last counts."""
        out, self.skins = {}, []
        nodes = [n for n in self.component.all("material").values() if n.active]
        every = set(range(len(self.shape.domains)))
        for n in nodes:
            what, chosen = f"material {n.name}", n.selections.get("")
            source = n
            if n.type == "Link":
                target, there = str(n.get("link", "")), self.model.all("material")
                # without one: the material of the same label, or the first, which COMSOL puts there
                source = there.get(target.rsplit("/", 1)[-1]) if target else next(
                    (m for m in there.values() if n.label and m.label == n.label),
                    next(iter(there.values()), None))
                if source is None:
                    self.report.refused(what, f"it refers to {target!r}, which is not in the file")
                    continue
            dimension = self.chosen.dimension(chosen or None, 3)
            if chosen and chosen.named and chosen.named in self.chosen.nodes:
                own = self.chosen.nodes[chosen.named].selections.get("")
                if chosen.dimension is None:
                    dimension = self.chosen.dimension(own, dimension)
            if dimension != 3:
                self.skins.append(
                    (n, source, self._pick(what, chosen, dimension) if dimension == 2 else set())
                )
                self.report.converted(what, "for the faces that refer to it")
                continue
            found = self._pick(what, chosen, 3, every)
            if self.void and chosen and chosen.voids:
                found = {*found, None}
            used = {i for i in found - self.layers}
            if not used:
                self.report.left_out(what, "no domain is made of it")
                continue
            # a later material takes the domain over, so only what stays is worked out
            out.update(dict.fromkeys(found, (n, source)))
        rule = self._equations(every)
        names = {}
        for n, source, w in {(id(a), id(rule[i])): (a, b, rule[i]) for i, (a, b) in out.items()}.values():
            mine = {i for i, (m, _) in out.items() if m is n and rule[i] is w}
            names[id(n), id(w)] = self._material(n, source, w, mine)
        for n in nodes:
            used = any(id(n) == m for m, _ in names) or any(n is m for m, _, _ in self.skins)
            if n.type != "" and not used and not any(
                    w == f"material {n.name}" for w, _, _ in self.report.entries):
                self.report.left_out(f"material {n.name}", "a later material takes all its domains")
        return {i: names[id(n), id(rule[i])] for i, (n, _) in out.items()}

    def _equations(self, every: set) -> dict:
        """For each domain the wave equation that holds there, which says how the permittivity is given: the
        last one that is on it, or the first of the physics, which is on all. A copy of that one has no type
        in the file either, and is on all as well where nothing else is chosen for it."""
        first, out = None, {}
        for p in (self.physics, *self.physics.features("PeriodicStructure")):
            for f in p.all("feature").values():
                copied = f.type == "" and f.tag.startswith("wee")
                if copied and first is None:
                    first = f
                elif (f.type in EQUATIONS or copied) and f.active:
                    what = f"{self.physics.tag} {f.name}"
                    found = self._pick(what, f.selections.get(""), 3, every if copied else None)
                    if (chosen := f.selections.get("")) and chosen.voids:
                        found = {*found, None}
                    out.update(dict.fromkeys(found, f))
                    self.report.converted(what, self._told(3, found))
        return {i: out.get(i, first) for i in (*every, None)}

    def _properties(self, source: Node, freq: float, equation: Node | None = None, own=None) -> dict:
        """What :meth:`_medium_along` gives for a material, with a permittivity for each axis if they
        differ. ``own``: the variables of its domains."""
        kind = self._property("components", "components", "") if self.flat and not self.turned else ""
        # in a plane, what the material is along an axis that the electric field does not have says nothing
        axes = {"inplane": (0, 1, 0), "outofplane": (2, 2, 2)}.get(kind, (0, 1, 2))
        each = [self._medium_along(d, source, freq, equation, own or {}) for d in axes]
        eps = [p.pop("permittivity") for p in each]
        if len(set(eps)) == 1 and each[0] == each[1] == each[2]:
            return {"permittivity": eps[0], **each[0]}
        system = str(equation.get("coordinateSystem", "") if equation else "")
        if system not in ("", "GlobalSystem"):
            raise ExpressionError("a permittivity that depends on the direction, whose axes are those of the "
                                  f"coordinate system {system}")
        if self.turned and eps[0] != eps[1]:                 # along the radius, and around the axis
            raise ExpressionError("a permittivity that is another one around the axis than along the radius")
        alike = each[0] == each[1] == each[2] and set(each[0]) <= {"loss_tangent", "conductivity"}
        if not alike or min(eps) < 1:
            raise ExpressionError("it depends on the direction, which goes for a permittivity from 1 only, "
                                  "with a loss that is the same for all of them")
        return {"permittivity": eps, **each[0]}

    def _medium_along(self, axis: int, source: Node, freq: float, equation: Node | None, own: dict) -> dict:
        """Permittivity, loss and conductivity of a material at a frequency along an axis. ``equation`` is the
        feature that says by what the material is described, and holds the values that are not those of the
        material."""
        kind = str(equation.get("DisplacementFieldModel", "")) if equation else ""
        needed = kind or ("RefractiveIndex" if self.physics.type in OPTICAL else "RelativePermittivity")
        if needed not in ("RelativePermittivity", "RefractiveIndex", "LossTangentDF", "LossTangent",
                          "DielectricLoss", "DrudeLorentzDispersionModel"):
            raise ExpressionError(f"a permittivity by the model {needed}")
        names = self.at(freq, **{"T": "293.15[K]", "pA": "1[atm]", **own})
        names.functions = dict(names.functions)
        groups = source.all("propertyGroup")
        for g in groups.values():
            for f in g.all("func").values():
                self._function(names, f, self.folder)
        get = lambda group, key: groups[group].get(key) if group in groups else None  # noqa: E731

        def one(group, key, own):
            """A value of the material, or the one that the wave equation puts in its place."""
            v, of = get(group, key), source
            if equation and equation.get(f"{own}_mat") == "userdef":
                v, of = equation.get(own, "1" if own in ("epsilonr", "mur", "n") else "0"), equation
            return None if v is None or v == [] else self._same(names, v, f"{key} of {of.name}", axis)

        eps, mu = one("def", "relpermittivity", "epsilonr"), one("def", "relpermeability", "mur")
        sigma = one("def", "electricconductivity", "sigma")
        index, lost = one("RefractiveIndex", "n", "n"), one("RefractiveIndex", "ki", "ki")
        prime, tan = one("LossTangentDF", "epsilonPrim", "epsilonPrimDF"), one(
            "LossTangentDF", "tanDelta", "tanDelta")
        terms = get("DispersionModelSellmeierStandard", "ODsma")
        more = get("DispersionModelSellmeierModified2", "ODsmc")
        if index is None and more:                           # a constant, two strengths, two squares in um^2
            v, square = [names(t).number for t in more], (C0 / freq * 1e6) ** 2
            index = Value(cmath.sqrt(v[0] + sum(b * square / (square - c) for b, c in zip(v[1:3], v[3:]))))
        if index is None and terms:                          # three strengths, and three squares in um^2
            v, square = [names(t).number for t in terms], (C0 / freq * 1e6) ** 2
            index = Value(cmath.sqrt(1 + sum(b * square / (square - c) for b, c in zip(v[:3], v[3:]))))
        magnetic = {}
        if mu is not None and abs(mu.number - 1) > 1e-6:
            mu = complex(mu.number)
            if mu.real <= 0 or mu.imag > 1e-12 * mu.real:
                raise ExpressionError(f"a relative permeability of {mu:.4g}; OpenEM's descriptions take one "
                                      "above 0, with or without a loss")
            magnetic = {"permeability": _round(mu.real)}
            if mu.imag < -1e-12 * mu.real:
                magnetic["magnetic_loss_tangent"] = _round(-mu.imag / mu.real)
        if needed == "DrudeLorentzDispersionModel":
            value = self._resonances(names, equation, freq, axis)
        elif needed in ("LossTangent", "DielectricLoss"):
            real = one(needed, "epsilonPrim", "epsilonPrim")
            if real is None:
                raise ExpressionError("no permittivity is given")
            own = "delta" if needed == "LossTangent" else "epsilonBis"
            lost = one(needed, own, own)
            lost = lost.number if lost is not None else 0.0
            value = complex(real.number) - 1j * (real.number * math.tan(lost) if own == "delta" else lost)
        elif prime is not None and (needed == "LossTangentDF" or eps is None):
            value = complex(prime.number) * (1 - 1j * (tan.number if tan is not None else 0))
        elif index is not None and (needed == "RefractiveIndex" or eps is None):
            value = (complex(index.number) - 1j * (lost.number if lost is not None else 0)) ** 2
        elif eps is not None:
            value = complex(eps.number)
        elif sigma is not None and sigma.to("S/m") >= METAL:
            value = 1 + 0j
        else:
            raise ExpressionError("neither a permittivity nor a refractive index is given")
        if value.imag > 1e-12 or not value:
            raise ExpressionError(f"a relative permittivity of {value:.4g}; OpenEM's descriptions take one "
                                  "with a loss or without, which is not 0")
        if value.real < 1:
            if magnetic:
                raise ExpressionError("a magnetic material with a relative permittivity below 1")
            return {"permittivity": _round(value.real), "permittivity_imag": _round(-value.imag)}
        out = {"permittivity": _round(value.real), **magnetic}
        conductivity = sigma.to("S/m").real if sigma is not None and sigma.number else 0.0
        if conductivity >= METAL:
            magnetic.pop("magnetic_loss_tangent", None)      # next to nothing beside that of the currents
            return {"permittivity": 1.0, "conductivity": conductivity, **magnetic}
        if value.imag and conductivity:
            conductivity += -value.imag * 2 * math.pi * freq * 8.8541878128e-12
            return {**out, "conductivity": _round(conductivity)}
        if value.imag:
            return {**out, "loss_tangent": _round(-value.imag / value.real)}
        return {**out, "conductivity": _round(conductivity)} if conductivity else out

    def _resonances(self, names: Names, equation: Node, freq: float, axis: int) -> complex:
        """The permittivity of charges that are free or bound, for exp(+j w t):
        ``eps_inf + sum f wp^2 / (w0^2 - w^2 + j w G)``. The terms are rows of the wave equation, or features
        below it."""
        rows = [[_list(equation.get(k, "0")) for k in ("f", "omega0", "damp")]] + [
            [_list(f.get(f"item.{k}", "0")) for k in ("f", "omega0", "damp")]
            for f in equation.features("DrudeLorentzPolarization")]
        others = [f.type for f in equation.features() if f.type not in ("DrudeLorentzPolarization", "")]
        if others:
            raise ExpressionError(f"a permittivity with a feature of the type {others[0]}")

        def number(v) -> float:
            """In SI units, where an angular frequency may count radians or not."""
            return float(np.real(names(v[0] if isinstance(v, list) else v).number))

        wp, w = number(equation.get("omegap", "0")), 2 * math.pi * freq
        value = complex(self._same(names, equation.get("epsilonInf", "1"), "epsilonInf", axis).number)
        for f, w0, rate in (one for row in rows for one in itertools.zip_longest(*row, fillvalue="0")):
            value += number(f) * wp**2 / (number(w0)**2 - w**2 + 1j * w * number(rate))
        return value

    @staticmethod
    def _same(names, v, what, axis: int | None = None) -> Value:
        """The one number of a tensor that is the same in all directions, or its number along an axis."""
        rows = [names(t) for t in _list(v)]
        if len(rows) == 1:
            return rows[0]
        if len(rows) not in (3, 6, 9):
            raise ExpressionError(f"{what} has {len(rows)} entries")
        places = {3: (0, 1, 2), 6: (0, 2, 5), 9: (0, 4, 8)}[len(rows)]
        on = [rows[i].number for i in places]
        off = [r.number for i, r in enumerate(rows) if i not in places]
        if any(off) or axis is None and max(abs(x - on[0]) for x in on) > 1e-9 * max(abs(on[0]), 1e-30):
            raise ExpressionError(f"{what} depends on the direction")
        return rows[places[axis or 0]]

    def _material(self, n: Node, source: Node, equation: Node | None, domains) -> str:
        """Put a material into the description and give its name."""
        what, rows = f"material {n.name}", None
        try:
            own = self._variables_on(domains)
            p, *ends = (self._properties(source, f, equation, own) for f in (
                self.middle, self.band["min"] * 1e9, self.band["max"] * 1e9))
            if ends[0] != ends[1]:
                rows = self._rows(p, lambda f: self._properties(source, f, equation, own))
        except ExpressionError as e:
            self.report.refused(what, str(e))
            p, ends = {"permittivity": 1.0}, []
        name = (source.label or n.label or n.tag).strip().lower()
        name = name if name not in ("pec", "vacuum") else f"{name} {n.tag}"
        told = self._told(3, domains) if domains else ""
        if p == {"permittivity": 1.0}:
            self.report.converted(what, f"air; {told}")
            return "air"
        given = p
        if rows:
            given = {"permittivity_table": rows}
        if name == "air" or self.materials.get(name, given) != given:
            name = f"{name} ({n.tag})"
        self.materials[name] = given
        if rows:
            ends = (f"{real:.5g}{imag:+.3g}i at {ghz:.6g} GHz" for ghz, real, imag in (rows[0], rows[-1]))
            self.report.converted(what, f"a table of its permittivity at {len(rows)} frequencies of the "
                                  f"band, from {' to '.join(ends)}; {told}")
            return name
        said = ", ".join(f"{k.replace('_', ' ')} " + (
            f"{', '.join(f'{x:g}' for x in v)} along x, y, z" if isinstance(v, list) else f"{v:g}"
        ) for k, v in p.items())
        if any(np.any(abs(np.subtract(e.get(k, 0), v)) > 1e-6 * np.abs(v))
               for e in ends for k, v in p.items()):
            away = "those of free charges away from it" if min(_list(p["permittivity"])) < 1 else (
                "for the whole band")
            self.report.changed(what, f"{said}: its values at the middle of the band, {away}; {told}")
        else:
            self.report.converted(what, f"{said}; {told}")
        return name

    # -- faces --------------------------------------------------------------------------------

    def _faces(self) -> None:
        """What lies on the faces: the condition that comes last counts."""
        near = self.shape.sides()
        solved = [i for i in range(len(self.shape.domains)) if i not in self.metal and i not in self.layers]
        inside = set(solved)
        for k, d in near.items():
            mine = [i for i in d if i in inside]
            if len(mine) == 1 and not any(i in self.layers for i in d) and not (self.void and len(d) == 1):
                self.on[k] = ("pec", None)                   # nothing said: a perfect conductor
        if self.void and (free := set(range(len(self.shape.faces))) - set(near)):
            self.report.refused(f"physics {self.physics.name}", "faces in the space around the bodies, which "
                                f"belong to none of them; {self._told(2, free)}")
        if self.flat and not self.turned:
            self.on.update(dict.fromkeys(self.built.plane.caps, (self.walls[0], None)))
        self.fed, self.lights, self.entering = [], [], []
        for f in self.physics.features():
            self._feature(f)
        if self.beyond:
            self._on_Scattering(self.beyond, f"multiphysics {self.beyond.name}")
        if self.physics.type == ASYMPTOTIC:                  # it gives nothing else
            self._on_FarFieldDomain(self.physics, f"physics {self.physics.name}")
        self._skin_deep(near)
        lost = [k for k in self.on if k not in near]
        if lost:
            self.report.left_out("conditions on faces outside all domains", self._told(2, lost))
        for p in self.physics.all("prop").values():
            if p.tag == "BackgroundField" and p.get("SolveFor") == "scatteredField":
                self.outside = p
        if self.physics.type == ASYMPTOTIC:                  # it has such a wave even if nobody sets one
            self.outside = copy.copy(self.physics.all("prop").get("BackgroundField", Node("prop", "wave")))
            self.outside.settings = {"WaveType": "LinearPolByAngle", **self.outside.settings}

    def _skin_deep(self, near: dict) -> None:
        """What the faces of a body to the field say about its inside, which is not solved: it is made of the
        metal that all of them are made of, and a port all around it goes through free space."""
        metal = dict(self.metal)
        for i, name in metal.items():
            on = [self.on.get(k, ("", None)) for k in self.shape.domains[i]["faces"]
                  if any(j not in metal for j in near[k]) or len(near[k]) == 1]
            if name != "pec" or not on or on.count(on[0]) < len(on):
                continue
            if on[0][0] == "metal":
                self.metal[i] = on[0][1]
            elif on[0][0] == "port":
                del self.metal[i]
                self.medium[i] = self.around

    def _feature(self, f: Node) -> None:
        what = f"{self.physics.tag} {f.name}"
        for command in f.commands():
            if command not in HARMLESS:
                self.report.refused(what, f"the command {command}")
        handle = getattr(self, f"_on_{f.type}", None)
        if f.type in ("", "DomainPerfectElectricConductor", *EQUATIONS):
            return                                           # told where the domains are read
        if f.type == "MixedModeSparameters":
            self.report.left_out(
                what, "it evaluates a result: the S-parameters between single ports hold the same"
            )
        elif handle is None:
            self.report.refused(what, f"a feature of the type {f.type}")
        else:
            handle(f, what)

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

    def _on_GlobalEquations(self, f, what):
        """Unknowns of their own, which only matter to the wave where a feature of the physics uses one."""
        own = [str(name) for row in _list(f.get("name", [])) for name in _list(row) if name]
        used = [g.name for g in self.physics.features() if g is not f and any(
            re.search(rf"\b{re.escape(name)}\b", repr(g.settings)) for name in own)]
        if used or not own:
            self.report.refused(what, f"equations for {', '.join(own) or 'unknowns without a name'}"
                                + (f", which {', '.join(used)} uses" if used else ""))
        else:
            self.report.left_out(what, f"no feature of the physics uses {', '.join(own)}")

    def _on_Scattering(self, f, what):
        faces = self._put(f, what, "open", None)
        enters = str(f.get("IncidentField", "NoIncidentField"))
        if faces and enters not in ("NoIncidentField", "none", "None"):
            self.entering.append((f, what, faces, enters))
        elif faces:
            self.report.changed(what, f"OpenEM's absorber begins there; {self._told(2, faces)}")

    def _on_MatchedBoundaryCondition(self, f, what):
        self._on_Scattering(f, what)

    def _on_FieldContinuity(self, f, what):
        self.report.converted(what, "the field is the same on both sides of every face as it is")

    def _on_SymmetryPlane(self, f, what):
        kind = str(f.get("Symmetry_type", "pmc")).lower()
        if kind in ("pmc", "pec"):
            self._put(f, what, kind)
        else:
            self.report.refused(what, f"a symmetry plane of the type {kind}")

    def _on_Impedance(self, f, what):
        """The surface of a metal that is not a part of the model. It has a field on one side only, so a face
        between two domains stays open, whatever the selection says."""
        near, chosen = self.shape.sides(), self._pick(what, f.selections.get(""), 2)
        between = {k for k in chosen if sum(i not in self.metal for i in near.get(k, ())) > 1}
        if between:
            self.report.left_out(what, "a surface of a metal has the field on one side, and here it is "
                                 f"solved on both, so the face stays open; {self._told(2, between)}")
        if between != chosen or not chosen:
            self._foil(f, what, None, chosen - between)

    def _on_TransitionBoundaryCondition(self, f, what):
        self._foil(f, what, self.names(f.get("d", "0.01[mm]")).to(self.unit),
                   self._pick(what, f.selections.get(""), 2))

    def _foil(self, f, what, thick, faces):
        """Faces of a real metal, as the surface of a body or as a foil of this thickness. A layer that is far
        thinner than the wave in it is a film, and any other layer a body of its thickness."""
        if not faces:
            self.report.left_out(what, "it is on no face")
            return
        source = next((s for n, s, on in reversed(self.skins) if faces <= on), None)
        try:
            if thick and (film := self._film(f, source, thick)) is not None:
                self._cover(f, what, faces, source, film)
                return
            if source is None and not thick:
                raise ExpressionError("its faces have no material")
            p = self._properties(source or Node("material", f.tag), self.middle,
                                 self._layer(f) if thick else None)
            if p.get("conductivity", 0.0) < METAL:
                if not thick:
                    raise ExpressionError("its faces are not made of a metal")
                self._coat(f, what, faces, source, p, thick)
                return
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

    def _film(self, f, source, thick) -> dict | None:
        """The film for a layer of this thickness, {} if nothing is in it, None if it is too thick for one:
        where the field changes across it by more than some 4 %."""
        d = thick * self.names.within("1")(f"1[{self.unit}]").to("m")
        kind = f.get("DisplacementFieldModel", "RefractiveIndex" if self.physics.type in OPTICAL
                     else "RelativePermittivity")
        group = source.all("propertyGroup") if source is not None else {}

        def resistance(freq: float) -> complex | None:
            names = self.at(freq, T="293.15[K]", pA="1[atm]")

            def one(own, of, key, default) -> complex:
                if f.get(f"{own}_mat") == "userdef":
                    v = f.get(own, default)
                elif of in group and group[of].get(key) not in (None, []):
                    v = group[of].get(key)
                elif source is None:
                    raise ExpressionError("its faces have no material")
                else:
                    v = default
                return complex(self._same(names, v, key).number)

            if kind == "RefractiveIndex":
                index = one("n", "RefractiveIndex", "n", "1") - 1j * one("ki", "RefractiveIndex", "ki", "0")
                eps, sigma = index**2, 0.0
            elif kind == "RelativePermittivity":
                eps = one("epsilonr", "def", "relpermittivity", "1")
                sigma = one("sigmabnd", "def", "electricconductivity", "0")
            elif kind == "LossTangentDF":
                lost, sigma = one("tanDelta", kind, "tanDelta", "0"), 0.0
                eps = one("epsilonPrimDF", kind, "epsilonPrim", "1") * (1 - 1j * lost)
            else:
                raise ExpressionError(f"a thin layer whose permittivity is given by the model {kind}")
            if abs(one("murbnd", "def", "relpermeability", "1") - 1) > 1e-6:
                return None
            w = 2 * math.pi * freq
            whole = eps + sigma / (1j * w * EPS0)            # with the currents, for exp(+j w t)
            if abs(cmath.sqrt(whole)) * w / C0 * d > 0.35:
                return None
            return 0.0 if abs(whole - 1) < 1e-9 else 1 / (1j * w * EPS0 * (whole - 1) * d)

        z = [resistance(v * 1e9) for v in (self.middle / 1e9, self.band["min"], self.band["max"])]
        if None in z:
            return None
        if not z[0]:
            return {}
        w = 2 * math.pi * self.middle
        if z[0].real < -1e-9 * abs(z[0]) or z[0].imag < -0.01 * abs(z[0]):
            return None                          # a dielectric, which has no film in a description
        out = {"sheet_resistance": _round(max(z[0].real, 0.0))}
        if z[0].imag > 1e-3 * abs(z[0]):
            out["sheet_inductance"] = _round(z[0].imag / w)
        off = max(abs(a - complex(z[0].real, z[0].imag * v * 1e9 / self.middle)) / abs(a)
                  for a, v in zip(z[1:], (self.band["min"], self.band["max"])))
        if off > 0.02:
            self.report.changed(f"{self.physics.tag} {f.tag}", "its film has one resistance and one "
                                "inductance, those at the middle of the band: up to "
                                f"{100 * off:.0f} % off at the ends")
        return out

    def _layer(self, f: Node) -> Node:
        """The feature of a layer with its medium under the names that a wave equation has for it."""
        own = {k.replace("sigmabnd", "sigma").replace("murbnd", "mur"): v for k, v in f.settings.items()}
        return Node(f.kind, f.tag, f.type, label=f.label, settings=own)

    def _coat(self, f, what, faces, source, medium: dict, thick: float) -> None:
        """Put a layer on faces that becomes a body of its thickness, one half of it on each side."""
        sides = self.shape.sides()
        if any(len(sides[k]) != 2 for k in faces):
            raise ExpressionError("a layer on a side of the model")
        name = ((source.label or source.tag) if source is not None else f.label or f.tag).strip().lower()
        if self.materials.get(name, medium) != medium:
            name = f"{name} ({f.tag})"
        self.materials[name] = medium
        self.on.update(dict.fromkeys(faces, ("coat", (name, thick))))
        self.report.changed(what, f"{name}: a body {thick:.4g} {self.unit} thick, where the model has a face "
                            f"with the properties of such a layer; {self._told(2, faces)}")

    def _coats(self) -> list:
        """The bodies of the layers on faces."""
        out, groups = [], {}
        for k, (kind, layer) in self.on.items():
            if kind == "coat" and k in self.cells.near:
                axis = bodies.flat_axis(*bodies.extent(self.shape, 2, [k]), self.near)
                groups.setdefault((layer, axis), set()).add(k)
        for ((name, thick), axis), faces in groups.items():
            if axis is not None:
                found = bodies.sheets(self.shape, faces, axis, self.near, thick)
            elif self.flat and not self.turned:
                found = [self._ribbon(k, thick) for k in sorted(faces)]
            else:
                self.report.refused(f"the layer {name}", "it is curved or slanted, in a model with three "
                                    f"dimensions; {self._told(2, faces)}")
                continue
            out += [{"name": "layer", **o, "material": name} for o in found]
        return out

    def _ribbon(self, k: int, thick: float) -> dict:
        """A curved or slanted line of a plane model with a thickness. Where it ends at the side of the box it
        goes on beyond it, as far as the box is wide."""
        sides = [np.array(self.shape.edges[n]["points"]) for n in self.shape.faces[k]["edges"]]
        line = next(p for p in sides if np.ptp(p[:, 2]) <= self.near)[:, :2]
        for end, beside in ((0, 1), (-1, -2)):
            p = line[end].copy()
            if np.any((np.abs(p - self.low[:2]) <= self.near) | (np.abs(p - self.high[:2]) <= self.near)):
                way = p - line[beside]
                line[end] = p + way / np.linalg.norm(way) * float((self.high - self.low)[:2].max())
        return {"shape": "polygon", "axis": "z", "vertices": bodies.ribbon(line, thick).tolist(),
                "range": [float(self.low[2]), float(self.high[2])]}

    def _cover(self, f, what, faces, source, film) -> None:
        """Put a film on faces."""
        if not film:
            self.report.left_out(what, "a layer of nothing")
            return
        sides = self.shape.sides()
        if any(len(sides[k]) != 2 for k in faces):
            raise ExpressionError("a film on a side of the model")
        name = ((source.label or source.tag) if source is not None else f.label or f.tag).strip().lower()
        if self.materials.get(name, film) != film:
            name = f"{name} ({f.tag})"
        self.materials[name] = film
        self.on.update(dict.fromkeys(faces, ("film", name)))
        self.report.converted(what, f"{name}; {self._told(2, faces)}")

    def _on_ElectricPointDipole(self, f, what):
        """A short current at points; in a plane model a line of current there, along z or across it."""
        plane = self.flat and not self.turned
        if self.turned:
            self.report.refused(what, "a dipole on a body that is turned around its axis")
            return
        try:
            if f.get("enpI") is not None:                    # a direction and a size
                way = f.get("enpI")
            else:
                way = f.get("pI") or ["0", "0", f.get("pIz", "0")]
            axis = self._along_one_axis(way)
            places = sorted(self._pick(what, f.selections.get(""), 1 if plane else 0))
        except (_Refused, ExpressionError) as error:
            self.report.refused(what, str(error))
            return
        if plane:                                            # points of the drawing
            drawn, middle = self.built.plane.built.shape.corners, np.mean(self.shape.corners[:, 2])
            at = [np.array([*drawn[i][:2], middle]) for i in places]
        else:
            at = [self.shape.corners[i] for i in places]
        self.sources += [{"type": "dipole", "center": _clean(p), "polarization": axis} for p in at]
        self.report.converted(what, f"a dipole along {axis} at " + ", ".join(_short(p) for p in at))

    def _on_BackgroundField(self, f, what):
        """A pulse that runs through a model in time. What is scattered of it at each frequency is a share of
        it, so that its shape and its start do not count."""
        # the fields count for a wave of one's own alone, and the others may have the value they begin with
        free = {"polarization2D", "centerFrequency", "offset", "Eb", "Hb", "StudyStep", "showPhysicsSymbols"}
        usual = {"WaveType": "ModulatedGaussianPulse", "waveDirection2D": "+x", "phaseVelocity": "c_const",
                 "waveImpedance": "Z0_const", "coordinateSystem": "GlobalSystem"}
        other = [k for k, v in f.settings.items() if k not in free and str(v) != usual.get(k)]
        if not self.flat or self.turned or str(f.get("polarization2D", "")) != "z" or other:
            self.report.refused(what, "a pulse from outside other than one along x in a plane model with its "
                                "electric field along z")
        else:
            self.outside = f

    def _on_LumpedPort(self, f, what):
        if f.get("PortType") is None and f.get("hPort") is not None:
            f.settings["PortType"] = "UserDefined"           # the height is given in this type alone
        elif self.turned and f.get("PortType") == "Coaxial":
            del f.settings["PortType"]                       # what it is around an axis if nothing is said
        if self._put(f, what, "wave" if self.turned else "port", None):
            self.fed.append((f, what))

    def _on_Port(self, f, what):
        if f.get("PortType") == "Periodic":
            faces = self._put(f, what, "open", None)
            if faces:
                first = not any(g.type == "Port" for g, *_ in self.lights)
                lit = str(f.get("PortExcitation", "on" if first else "off")).lower() in ("on", "true")
                self.lights.append((f, what, faces, lit))
            for g in f.features():
                self.report.converted(f"{what} {g.name}", "the diffraction orders hold every order with both "
                                      "polarizations")
            return
        if _field_of_its_own(f):
            first = not any(g.type == "Port" for g, _ in self.fed) and not self.entering
            if str(f.get("PortExcitation", "on" if first else "off")).lower() not in ("on", "true"):
                self.report.refused(what, "a port with a field of its own that only listens")
            elif faces := self._put(f, what, "open", None):
                self.entering.append((f, what, faces, "E0"))
            return
        if self._put(f, what, "wave", None):
            self.fed.append((f, what))

    def _on_LumpedElement(self, f, what):
        if self._put(f, what, "element", None):
            self.fed.append((f, what))

    def _on_FarFieldDomainInhomogeneous(self, f, what):
        self._on_FarFieldDomain(f, what)                     # OpenEM takes the layers from the objects

    def _on_FarFieldCalculation(self, f, what):
        self._on_FarFieldDomain(f, what)

    def _on_FarFieldDomain(self, f, what):
        if self.rings:
            self.report.left_out(what, "there is no far field without a source")
            return
        if self.flat and not self.turned:
            self.report.left_out(what, "the far field of a plane model, which has no end along z, is not "
                                 "computed: take the fields around the objects from a field monitor")
            return
        # what a body scatters is looked at over the frequencies, and the pattern of an antenna at a few
        scattered = self.outside or self._property("BackgroundField", "SolveFor", "") == "scatteredField"
        freqs = [_round(x) for x in np.linspace(self.band["min"], self.band["max"], min(
            self.band["points"], SCATTERED if scattered else PATTERNS))]
        self.monitors.append({"name": "far field", "type": "far_field", "frequencies": sorted(set(freqs))})
        self.report.converted(what, f"at {len(set(freqs))} of the frequencies")

    # -- periodic cells ------------------------------------------------------------------------

    def _on_PeriodicCondition(self, f, what):
        kind = f.get("PeriodicType", "Continuity")
        if kind == "Floquet" and f.get("Floquet_source") != "FromPeriodicPort":
            if self._put(f, what, "periodic", None):
                self.phased += ((f, what),)
        elif kind not in ("Floquet", "Continuity"):
            self.report.refused(what, f"a periodic condition of the type {kind}")
        else:
            self._put(f, what, "periodic")

    def _on_PeriodicStructure(self, f, what):
        """A cell that COMSOL closes by itself: periodic around z, or along x in a plane model, with a port
        for plane waves at its ends."""
        shape, near = self.shape, self.shape.sides()
        every = set(range(len(shape.domains)))
        mine = self._pick(what, f.selections.get(""), 3, every) - self.layers - set(self.metal)
        low, high = bodies.extent(shape, 3, mine)
        sides = {s: set() for s in range(6)}
        for k, d in near.items():
            if len([i for i in d if i in mine]) != 1 or any(i in self.metal for i in d):
                continue
            lo, hi = bodies.extent(shape, 2, [k])
            for s in range(6):
                axis, side = divmod(s, 2)
                at = (low, high)[side][axis]
                if abs(lo[axis] - at) <= self.near and abs(hi[axis] - at) <= self.near:
                    sides[s].add(k)
        up = self._upwards()
        bottom, top = 2 * up, 2 * up + 1
        area = float(np.prod(np.delete(high - low, up)))
        if all(sum(shape.faces[k]["measure"] for k in sides[s]) < (1 - bodies.EQUAL) * area
               for s in (bottom, top)):
            try:
                around = self._around_a_cell(mine)
            except ValueError as e:
                self.report.refused(what, f"a cell that is not a rectangle along x and y: {e}")
                return
        else:
            around = set().union(*(sides[s] for s in range(6) if s not in (bottom, top)))
        self.on.update(dict.fromkeys(around, ("periodic", f)))
        chosen = self._pick(what, f.selections.get("excitedPortSelection"), 2, set())
        lit = bottom if chosen and chosen <= sides[bottom] else top
        both = f.get("addListenerPort", True) not in (False, "off", "false", "0")
        ends = [s for s in (bottom, top) if s == lit or both]
        for s in ends:
            self.on.update(dict.fromkeys(sides[s], ("open", f)))
            self.lights.append((f, what, sides[s], s == lit))
        for g in f.features():
            self._feature(g)

    def _around_a_cell(self, domains) -> set:
        """The faces on the sides of a cell that is no rectangle."""
        if self.flat:
            raise ValueError("the model is a plane one")
        cell = self._lattice(domains)
        return {k for k, d in self.shape.sides().items() if sum(i in domains for i in d) == 1
                and cell.side(self._seen_from_above([k]), self.near) is not None}

    def _seen_from_above(self, faces) -> np.ndarray:
        edges = {e for k in faces for e in self.shape.faces[k]["edges"]}
        return bodies.points_of(self.shape, edges)[:, :2]

    def _lattice(self, domains) -> Lattice:
        """The plane covered with the outline of these domains. Raises ValueError where it cannot be."""
        faces = {k for i in domains for k in self.shape.domains[i]["faces"]}
        return Lattice(hull(self._seen_from_above(faces), self.near), self.near)

    def _slanted_cell(self, solved) -> Lattice | None:
        """The cell of a periodic model whose sides do not all lie across x and y."""
        faces = [k for k, (kind, _) in self.on.items() if kind == "periodic"]
        if self.flat or all(bodies.flat_axis(*bodies.extent(self.shape, 2, [k]), self.near) is not None
                            for k in faces):
            return None
        try:
            cell = self._lattice(solved)
        except ValueError:
            return None                                      # its faces are refused one by one
        on = {cell.side(self._seen_from_above([k]), self.near) for k in faces}
        return cell if on == set(range(len(cell.outline))) else None

    def _upwards(self) -> int:
        """The axis along which plane waves meet a periodic cell: z, and y in a plane model."""
        return 1 if self.flat and not self.turned else 2

    def _light(self) -> None:
        """The plane wave that falls on a periodic cell, and what is counted of it at its two ends."""
        lit = [x for x in self.lights if x[3]]
        if not self.lights or self.rings:
            return
        f, what, faces, _ = lit[0] if lit else self.lights[0]
        try:
            if len(lit) != 1:
                raise _Refused(f"{len(lit)} of its ports for plane waves are excited, and it takes one")
            axis, low, _ = self._flat(faces)
            across = [d for d in range(3) if d != axis]
            if axis != self._upwards():
                raise _Refused(f"its ports for plane waves do not lie across {'xyz'[self._upwards()]}")
            if any(self.sides[2 * d + e] != "periodic" for d in across for e in (0, 1)):
                raise _Refused("a port for plane waves takes periodic conditions on all four sides")
            side = int(abs(low[axis] - self.high[axis]) < abs(low[axis] - self.low[axis]))
            wave = (self._incidence_in_a_plane(f, side) if axis == 1 else
                    self._incidence(f, bool(side)))
        except (_Refused, ExpressionError) as e:
            self.report.refused(what, str(e))
            return
        beside = {j for k in faces for j in self.cells.near[k] if j in self.solved}
        media = {self.kind[j] for j in beside}
        if len(media) == 1:
            self.background = media.pop()                    # the angle is the one in the background
        # room for the wave, for what comes back behind it, and for the near field to die away
        room = 0.5 * self._wavelength(self.band["min"])
        for s in (2 * axis, 2 * axis + 1):
            if self.sides[s] == "pml":
                self.longer[s] = room
        sign, at = 2 * side - 1, (self.low, self.high)[side][axis]
        name = "xyz"[axis]
        self.sources = [{"type": "plane_wave", "axis": name, "direction": "+-"[side],
                         "position": _round(at + 0.4 * sign * room), **wave}]
        self.monitors.append({"name": "reflected", "type": "diffraction", "axis": name,
                              "position": _round(at + 0.7 * sign * room), "direction": "-+"[side]})
        if self.sides[2 * axis + 1 - side] == "pml":
            other = (self.high, self.low)[side][axis]
            self.monitors.append({"name": "transmitted", "type": "diffraction", "axis": name,
                                  "position": _round(other - 0.4 * sign * room), "direction": "+-"[side]})
        told = _tilted({"axis": name, **wave}) or "head on"
        self.report.converted(what, f"a plane wave along {'+-'[side]}{name}, {told}, its electric field "
                              f"{_pointing(wave)}, and the diffraction orders at the ends")
        if wave.get("angle") and self.cell:
            self.report.changed(what, "its azimuth is counted from the side of the cell closest to x; where "
                                "the cell looks different from its other sides, compare that with the model")
        if wave.get("angle") and self.band["max"] > self.band["min"]:
            self.report.changed(what, "its angle is that of the middle of the band: the phase between the "
                                "cells is the same at every frequency, so the angle differs at the others")

    def _incidence(self, f: Node, up: bool) -> dict:
        """Angle and polarization of the wave of a port, whose face lies across z with the model below it
        (``up``) or above it. A port gives the polarization of the wave that it sends back, which turns the
        other way than the one that falls in."""
        kind = f.get("Polarization", "LinearPol" if f.type == "PeriodicStructure" else "UserDefined")
        tilt = self._degrees(f, "alpha1_inc")
        around = self._degrees(f, "alpha2_inc") % 360
        if self.cell:                                        # counted from a side of the cell
            around = (around + self.cell.turn) % 360
        turns = round(around / 90)
        plane, names = turns % 2, "xy"
        if abs(around - 90 * turns) > 1e-6:                  # the plane of incidence holds neither x nor y
            plane, turns, names = 0, 0, "ps" if abs(tilt) > 1e-9 else "xy"
        tilt = _round(tilt if turns % 4 < 2 else -tilt)
        if kind == "LinearPol":
            if str(f.get("LinearPol", "TE")) not in ("TE", "TM"):
                raise _Refused(f"a polarization of the type {f.get('LinearPol')}")
            field = plane if f.get("LinearPol", "TE") == "TM" else 1 - plane
        elif kind == "UserDefined" and f.get("InputType", "E") == "E" and f.get("Eampl") is not None:
            e = np.array([complex(self.names(t).number) for t in f.get("Eampl")])
            if names == "ps":                         # the parts in the plane of incidence and across it
                c, s = math.cos(math.radians(around)), math.sin(math.radians(around))
                e[:2] = c * e[0] + s * e[1], c * e[1] - s * e[0]
            strong = np.abs(e) > 1e-9 * max(np.abs(e).max(), 1e-300)
            if strong[0] != strong[1]:
                field = int(strong[1])
            else:
                # the parts across the plane of incidence and in it, and which way they turn in exp(+j w t)
                parts = abs(e[1 - plane]), np.sqrt(abs(e[plane]) ** 2 + abs(e[2:]).sum() ** 2)
                turns_by = 2 * float(np.imag(e[0] * np.conj(e[1]))) / (abs(e[0]) * abs(e[1]) + 1e-300)
                if abs(parts[0] - parts[1]) > 1e-3 * max(parts) or abs(abs(turns_by) - 2) > 1e-3:
                    raise _Refused("its electric field is neither across the plane of incidence nor in it, "
                                   "nor does it turn on a circle")
                field = "left" if (turns_by > 0) == up else "right"
        elif kind == "CircularPol":
            # a structure gives the wave that falls in, a port the one that it sends back, of the other hand
            falls_in = f.type == "PeriodicStructure"
            hand = f.get("CircularPol", "rhcp" if falls_in else "lhcp")
            if hand not in ("rhcp", "lhcp"):
                raise _Refused(f"a circular polarization {hand}")
            field = "right" if (hand == "rhcp") == falls_in else "left"
        else:
            raise _Refused(f"a polarization of the type {kind}")
        out = {"polarization": field if isinstance(field, str) else names[field]}
        if tilt:
            out |= {"angle": tilt, "towards": "xy"[plane] if names == "xy" else _round(around)}
        return out

    def _degrees(self, f: Node, key: str) -> float:
        """An angle of a feature, whose plain numbers are in radians."""
        return math.degrees(self.names(f.get(key, "0")).to("rad"))

    def _incidence_in_a_plane(self, f: Node, side: int) -> dict:
        """The same in a plane model, whose ports lie across y. The angle counts as
        ``n x k = k sin(angle) z``, with the normal n that points out of the model."""
        kind = self._property("components", "components", "")
        if kind not in ("inplane", "outofplane"):
            raise _Refused("a plane wave on a plane model whose field has three components")
        tilt = _round(self._degrees(f, "alpha_inc") * (-1 if side else 1))
        out = {"polarization": "x" if kind == "inplane" else "z"}
        return {**out, "angle": tilt, "towards": "x"} if tilt else out

    def _from_outside(self) -> None:
        """A field from outside that the objects scatter, if it is a plane wave along an axis."""
        if self.outside is None or self.rings:
            return
        p = self.outside
        what = f"{self.physics.tag} {p.tag}"
        try:
            plane = self.flat and not self.turned
            kind = "pulse" if p.type == "BackgroundField" else p.get("WaveType", "UserDefined")
            if kind not in ("UserDefined", "UserDef", "LinearPolByAngle", "ElectricPointDipole", "pulse"):
                raise _Refused(f"a field from outside of the type {kind}")
            if set(self.sides[:4 if plane else 6]) != {"pml"}:
                raise _Refused("a wave from outside, and the model is not open on all sides")
            if kind == "ElectricPointDipole":
                self._dipole_outside(p, what)
                return
            if kind == "pulse":
                wave = {"axis": "x", "direction": "+", "polarization": "z"}
            elif kind == "LinearPolByAngle":
                wave = self._turned_wave(p)
            elif self.first is not None:
                wave = self._through_layers()
            else:
                wave = self._plane_wave(p.get("Eb", ["0", "0", "0"]))
        except (_Refused, ExpressionError) as e:
            self.report.refused(what, str(e))
            return
        self.sources = [{"type": "plane_wave", **wave, "box": "auto"}]
        told = f", {_tilted(wave)}," if "angle" in wave else ""
        self.report.converted(what, f"a plane wave along {wave['direction']}{wave['axis']}{told} with its "
                              f"electric field {_pointing(wave)}, in a box around the objects")
        self.report.changed("its strength", "the results are shares of the power of the wave and "
                            "cross-sections, which do not depend on it")
        if plane:
            size = self.high - self.low
            self.monitors.append({"name": "field", "type": "field", "size": _clean([*size[:2], 0.0]),
                                  "center": _clean((self.low + self.high) / 2)})

    def _dipole_outside(self, p: Node, what: str) -> None:
        """The field of a dipole that the bodies scatter: the dipole itself, which has that field."""
        way = self._along_one_axis(p.get("pQ", ["0", "0", "0"]))
        at = self._lengths(self.names, p.get("r0", ["0", "0", "0"]))
        if self.flat or np.any(at <= self.low) or np.any(at >= self.high):
            raise _Refused("a dipole outside the box around the model, or in a plane model")
        self.sources = [{"type": "dipole", "center": _clean(at), "polarization": way}]
        self.report.converted(what, f"a dipole along {way} at {_short(at)}")
        self.report.changed("the field from outside", "fields and patterns are those of the dipole and the "
                            "bodies together, where the model can show what the bodies scatter alone")

    def _along_one_axis(self, vector) -> str:
        e = np.abs([complex(self.names(t).number) for t in _list(vector)])
        if len(e) != 3 or np.count_nonzero(e > 1e-9 * max(e.max(), 1e-300)) != 1:
            raise _Refused("a dipole that is not along x, y or z")
        return "xyz"[int(np.argmax(e))]

    def _from_a_side(self) -> None:
        """A wave or a beam that comes in through an open side of the model."""
        for f, what, faces, kind in self.entering:
            told = self._told(2, faces)
            try:
                if len(self.entering) > 1 or self.sources:
                    raise _Refused("beside another source")
                if self.turned:
                    raise _Refused("in a model that is turned around its axis")
                if kind not in ("E0", "EField", "GaussianBeam"):
                    raise _Refused("given in another way than by its electric field")
                names = self._on_a_side(faces)
                way = self._way_in(f, names)
                axis = int(np.argmax(np.abs(way)))
                side = int(way[axis] < 0)
                low, high = bodies.extent(self.shape, 2, faces)
                if abs((low, high)[side][axis] - (self.low, self.high)[side][axis]) > self.near:
                    raise _Refused(f"from another side than {SIDES[2 * axis + side]}, which its direction "
                                   "asks for")
                if self.sides[2 * axis + side] != "pml":
                    raise _Refused("on a side of the box that is not open")
                room = 0.5 * self._wavelength(self.band["min"])      # for the source, and what comes back
                start = (self.low, self.high)[side][axis] + (0.4 if side else -0.4) * room
                self._at_its_peak(f, what, names, (low + high) / 2)
                source = (self._beam(f, faces, names, way, axis, start) if kind == "GaussianBeam" else
                          self._wave_in(f, faces, names, way, axis, start))
            except (_Refused, ExpressionError) as e:
                self.report.refused(what, f"a field that comes in through an open side, {kind}: {e}; {told}")
                continue
            media = {self.kind[j] for k in faces for j in self.cells.near[k] if j in self.solved}
            if len(media) == 1:
                self.background = media.pop()
            self.longer[2 * axis + side] = room
            self.sources = [source]
            self._count_at_the_sides(axis, side, room)
            lean = (f", at {source['angle']:g} degrees towards {source['towards']}," if "angle" in source
                    else "")
            self.report.converted(what, f"a {source['type'].replace('_', ' ')} along {source['direction']}"
                                  f"{source['axis']}{lean} with its electric field {_pointing(source)}; "
                                  f"{told}")
            self.report.changed("its strength", "the source carries one watt, so the fluxes are shares of "
                                "its power")

    def _at_its_peak(self, f: Node, what: str, names: Names, place) -> None:
        """Take the time ``t`` in ``names`` where a field that is given over time is strongest, seen at a
        place of the side. Results over the frequencies are divided by the spectrum of the pulse."""
        study = self.model.all("study").get(self.model.solved) or _studied(self.model)
        clock = next(iter(study.features("Transient")), None) if study is not None else None
        if self.physics.type not in IN_TIME or clock is None:
            return
        given = _list(f.get("E0i" if f.type != "Port" else "E0") or [])
        metre = self.names.within("1")(f"1[{self.unit}]").to("m")
        names.texts.update({a: f"{float(v) * metre!r}[m]" for a, v in zip("xyz", place)})

        def strength(t: float) -> float:
            names.set("t", f"{t!r}[s]")
            return float(np.linalg.norm([complex(names(text).number) for text in given]))

        most = max(self._times(clock), key=strength)
        if not strength(most):
            raise _Refused("zero at all times of the study")
        self.report.changed(what, "the field is a pulse in time: what counts here is how it points and "
                            "how it changes along the side, since the spectrum of the pulse is divided out")

    def _on_a_side(self, faces) -> Names:
        """The names of the model on faces: with the variables of the domains beside them, and where the faces
        are flat with the normal that points out of the model."""
        beside = {j for k in faces for j in self.cells.near[k] if j in self.solved}
        more, tag = {}, self.physics.tag
        for node in self.component.all("variable").values():
            chosen = node.selections.get("")
            if node.active and chosen and (chosen.items or chosen.named):
                try:
                    there = self.chosen.of(chosen, 3, set())
                except SelectionError:                       # variables on faces or edges
                    continue
                if beside and beside <= there:
                    more.update(node.settings)
        low, high = bodies.extent(self.shape, 2, faces)
        axis = bodies.flat_axis(low, high, self.near)
        if axis is not None:
            out = 1 if abs(low[axis] - self.high[axis]) < abs(low[axis] - self.low[axis]) else -1
            more.update({f"{tag}.n{a}": str(out if d == axis else 0) for d, a in enumerate("xyz")})
        media = {self.kind[j] for j in beside}
        if len(media) == 1 and not self._by_axis(*media):
            eps = self._densest(media.pop())
            more[f"{tag}.k"] = f"{2 * math.pi * self.middle / C0 * math.sqrt(max(eps, 1e-12))!r}[1/m]"
        return self.at(self.middle, **more)

    def _way_in(self, f: Node, names: Names) -> np.ndarray:
        """The direction in which a field that is given on a side travels, of length 1."""
        tag = self.physics.tag
        if "k1" in getattr(self.physics.all("prop").get("WaveVector"), "settings", {}):
            given = self._property("WaveVector", "k1", None)
        elif self.physics.type == "ElectromagneticWavesBeamEnvelopes":
            given = [f"{tag}.k", "0", "0"]                   # what the program takes unless it is told
        else:
            given = f.get("kdir", [f"-{tag}.n{a}" for a in "xyz"])
        way = np.array([names(t).number for t in _list(given)], dtype=complex)
        size = np.linalg.norm(way)
        if way.size != 3 or np.any(np.abs(way.imag) > 1e-9 * size) or not size:
            raise _Refused("its direction is not one of three numbers")
        return way.real / size

    def _lengths(self, names: Names, texts) -> np.ndarray:
        """Lengths in the unit of the drawing."""
        m, out = self.names.within("1")(f"1[{self.unit}]").to("m"), []
        for text in _list(texts):
            v = names(text)
            if v.number and not any(v.dim):
                raise _Refused(f"the length {text!r} has no unit")
            out.append(v.to("m") / m if v.number else 0.0)
        return np.array(out, dtype=complex).real

    def _beam(self, f: Node, faces, names: Names, way, axis: int, start: float) -> dict:
        """A Gaussian beam that is given by its waist ``w0`` at the distance ``p0`` along the beam from a
        point of reference, here from the plane at ``start`` across ``axis``."""
        waist, ahead = self._lengths(names, [f.get("w0", "0"), f.get("p0", "0")])
        if not waist > 0:
            raise _Refused("a beam without a waist")
        plane, across = self.flat, [d for d in range(3) if d != axis]
        tilted = [d for d in across if abs(way[d]) > 1e-9]
        if len(tilted) > 1 or plane and 2 in tilted:
            raise _Refused("its direction is not in a plane of two of the axes")
        at, point = self._reference(f, faces, names), np.zeros(3)
        along = (start - at[axis]) / way[axis]               # from the point of reference to the plane
        point = at + along * way
        if any(not self.low[d] < point[d] < self.high[d] for d in tilted):
            raise _Refused("its axis does not meet the side of the box")
        out = {"type": "gaussian_beam", "axis": "xyz"[axis], "direction": "+" if way[axis] > 0 else "-",
               "center": _clean(point), "waist": _round(waist), "focus": _round(ahead - along)}
        if tilted:
            lean = math.degrees(math.asin(way[tilted[0]]))
            out.update(angle=_round(lean), towards="xyz"[tilted[0]])
        given = f.get("Eg0NN" if f.get("inputQuantity") == "Power" else "Eg0", None)
        out["polarization"] = self._across_the_way(names, given, axis, tilted)
        if plane:
            out["uniform"] = "z"
        return out

    def _reference(self, f: Node, faces, names: Names) -> np.ndarray:
        """The point from which the place of the waist of a beam counts."""
        nodes, plane = [g for g in f.features("ReferencePoint") if g.active], self.flat
        middle = (self.low + self.high) / 2
        if not nodes:                                        # the middle of the sides themselves
            share = np.array([self.shape.faces[k]["measure"] for k in faces])
            return share @ np.array([self.shape.faces[k]["center"] for k in faces]) / share.sum()
        g = nodes[0]
        if g.get("refPosDefinition") == "UserDefined":
            at = self._lengths(names, g.get("refPos", ["0", "0", "0"]))
        else:
            chosen = sorted(self._pick(f"{f.tag} {g.tag}", g.selections.get(""), 1 if plane else 0))
            drawn = self.built.plane.built.shape.corners if plane else self.shape.corners
            if not chosen:
                raise _Refused("its point of reference is not given")
            at = np.mean([[*drawn[i][:2], 0.0] if plane else drawn[i] for i in chosen], axis=0)
        return np.array([at[0], at[1], middle[2] if plane else at[2]])

    def _wave_in(self, f: Node, faces, names: Names, way, axis: int, start: float) -> dict:
        """The plane wave of an electric field that is the same all over a side."""
        if abs(way[axis]) < 1 - 1e-9:
            raise _Refused("a plane wave at an angle to the side that it comes in through")
        low, high = bodies.extent(self.shape, 2, faces)
        across = [d for d in range(3) if d != axis]
        if any(low[d] > self.low[d] + self.near or high[d] < self.high[d] - self.near for d in across):
            raise _Refused("through a part of a side only")
        if f.type == "Port" and (beta := f.get("beta")) is not None:
            if abs(names(beta).to("1/m") / names(f"{self.physics.tag}.k").to("1/m") - 1) > 1e-3:
                raise _Refused("its propagation constant is not that of a wave straight through the side")
        given = f.get("E0i" if f.type != "Port" else "E0")
        beam = self._profile(given, names, axis, low, high)
        if beam is not None:
            ahead = abs((high if way[axis] < 0 else low)[axis] - start)
            beam["center"][axis] = start
            return {"type": "gaussian_beam", "axis": "xyz"[axis], "direction": "+" if way[axis] > 0 else "-",
                    "center": _clean(beam["center"]), "waist": beam["waist"], "focus": _round(ahead),
                    "polarization": self._across_the_way(names, given, axis, []),
                    **({"uniform": "z"} if self.flat else {})}
        field = self._across_the_way(names, given, axis, [])
        if any(self.sides[2 * d + e] == "pml" for d in across for e in (0, 1)):
            self.report.changed(f"{self.physics.tag} {f.name}", "the wave starts from the whole side, as in "
                                "the model. Where the sides beside it are open it loses its edges, and "
                                "further on it is not quite even")
        return {"type": "plane_wave", "axis": "xyz"[axis], "direction": "+" if way[axis] > 0 else "-",
                "position": _round(start), "polarization": field}

    def _profile(self, given, names: Names, axis: int, low, high) -> dict | None:
        """The middle and the waist of a field that changes along a side as a Gaussian beam does at its waist;
        None for one that is the same all over. ``names`` are left at the place where it is strongest."""
        across = [d for d in range(3) if d != axis and not (self.flat and d == 2)]
        lines = [np.linspace(low[d], high[d], 201 if len(across) == 1 else 31) for d in across]
        places = np.tile((low + high) / 2, (math.prod(map(len, lines)), 1))
        places[:, across] = np.stack(np.meshgrid(*lines, indexing="ij"), axis=-1).reshape(-1, len(across))
        metre = self.names.within("1")(f"1[{self.unit}]").to("m")

        def at(place) -> np.ndarray:
            for a, v in zip("xyz", place):
                names.set(a, f"{float(v) * metre!r}[m]")
            return np.array([complex(names(t).number) for t in _list(given or [])])

        e = np.array([at(p) for p in places])
        size = np.linalg.norm(e, axis=1)
        top = int(size.argmax())
        at(places[top])
        if not size[top] or np.abs(e - e[top]).max() <= 1e-6 * size[top]:
            return None
        seen, r = size > 1e-4 * size[top], places[:, across] - places[top, across]
        rows = np.column_stack([np.ones(len(r)), r, (r**2).sum(axis=1)])
        fit = np.linalg.lstsq(rows[seen] * size[seen, None], np.log(size[seen]) * size[seen], rcond=None)[0]
        bell = np.exp(rows @ fit)[:, None] * e[top] / size[top]
        if fit[-1] < 0 and np.abs(e - bell).max() < 0.01 * size[top]:
            ends = np.any((places[:, across] == low[across]) | (places[:, across] == high[across]), axis=1)
            if size[ends].max() > 0.05 * size[top]:
                raise _Refused("a beam that the ends of the side cut off")
            middle = places[top].copy()
            middle[across] -= fit[1:-1] / (2 * fit[-1])
            return {"center": middle, "waist": _round(1 / math.sqrt(-fit[-1]))}
        raise _Refused("its strength along the side is neither even nor that of a Gaussian beam")

    def _across_the_way(self, names: Names, given, axis: int, tilted: list) -> str:
        """The axis of the polarization of a wave: the one across its direction that an electric field is
        along, or the one it is tilted towards for a field in the plane of incidence."""
        e = np.abs([complex(names(t).number) for t in _list(given or [])])
        strong = {d for d, v in enumerate(e) if v > 1e-9 * e.max()} if e.size == 3 and e.max() > 0 else set()
        level = {d for d in range(3) if d != axis and d not in tilted}
        if tilted and strong and not strong & level:
            return "xyz"[tilted[0]]
        if len(strong) != 1 or not strong <= level:
            raise _Refused("its electric field is not along one of the axes across it")
        return "xyz"[strong.pop()]

    def _count_at_the_sides(self, axis: int, side: int, room: float) -> None:
        """Monitors for the power that leaves through each open side; through the side at which the wave comes
        in it is counted behind the source."""
        size, middle = self.high - self.low, (self.low + self.high) / 2
        step = self._wavelength() / CELLS_PER_WAVELENGTH
        for s, kind in enumerate(self.sides):
            d, upper = divmod(s, 2)
            if kind != "pml":
                continue
            out = 0.7 * room if (d, upper) == (axis, side) else -step
            at, wide = middle.copy(), size.copy()
            at[d], wide[d] = (self.low, self.high)[upper][d] + (out if upper else -out), 0.0
            self.monitors.append({"name": "reflected" if out > 0 else f"through {SIDES[s]}", "type": "flux",
                                  "center": _clean(at), "size": _clean(wide)})
        if self.flat:
            self.monitors.append({"name": "field", "type": "field", "center": _clean(middle),
                                  "size": _clean([*size[:2], 0.0])})

    def _watched(self) -> None:
        """Count the power at ports that only listen, while a wave from outside drives the model."""
        if self.driven:
            self.report.refused(f"the port {self.driven[0]}", "it is excited beside a field that comes in "
                                "through a side")
        step = self._wavelength() / CELLS_PER_WAVELENGTH
        for p in self.ports:
            at = [min(max(c, lo + step), hi - step) if not wide else c for c, wide, lo, hi in
                  zip(p["center"], p["size"], self.low, self.high)]
            self.monitors.append({"name": p["name"], "type": "flux", "center": _clean(at), "size": p["size"]})
            self.report.changed(f"the port {p['name']}", "it only listens, and a monitor in its place counts "
                                "all the power there, whatever mode it is in")
        self.ports, self.driven, self.guides = [], [], {}

    def _turned_wave(self, p: Node) -> dict:
        """Direction and polarization of a wave along x with its field along z that is turned around x (roll),
        then around y (pitch) and then around z (yaw)."""
        turn = np.eye(3)
        for axis, key in enumerate(("angleRoll", "anglePitch", "angleYaw")):
            a = self.names(p.get(key, "0")).to("rad").real
            u, v = (axis + 1) % 3, (axis + 2) % 3
            step = np.eye(3)
            step[u, u] = step[v, v] = math.cos(a)
            step[v, u], step[u, v] = math.sin(a), -math.sin(a)
            turn = step @ turn
        along, field = turn[:, 0], turn[:, 2]
        for axis in np.argsort(-np.round(np.abs(along), 9), kind="stable"):
            out = {"axis": "xyz"[axis], "direction": "+" if along[axis] > 0 else "-"}
            side = np.delete(along, axis)
            sine = float(np.hypot(*side))
            if sine < 1e-9 and np.abs(field).max() > 1 - 1e-9:
                return {**out, "polarization": "xyz"[int(np.argmax(np.abs(field)))]}
            angle = math.degrees(math.asin(min(sine, 1.0)))
            if sine < 1e-9 or angle > ANGLE_MAX:
                continue
            across = abs(float(np.delete(field, axis) @ (-side[1], side[0]))) / sine
            if min(across, abs(across - 1)) < 1e-9:
                return {**out, "polarization": "ps"[across > 0.5], "angle": _round(angle),
                        "towards": _round(math.degrees(math.atan2(side[1], side[0])) % 360)}
        raise _Refused("a wave from outside whose field is neither in the plane that its direction makes "
                       "with x, y or z nor across it")

    def _through_layers(self) -> dict:
        """The plane wave that the first of two physics sends through layers without the bodies. OpenEM has
        the wave in the layers by itself, so that the one that falls on them is all it needs."""
        first, near = self.first, self.chosen.near
        lit, around = [], set()
        for f in first.features():
            what = f"{first.tag} {f.name}"
            if f.type == "Port" and f.get("PortType") == "Periodic":
                on = str(f.get("PortExcitation", "on" if not lit else "off")).lower() in ("on", "true")
                faces = self._pick(what, f.selections.get(""), 2)
                if on:
                    lit.append((f, faces))
                self.report.converted(what, "where the wave comes from" if on else "the wave goes on there "
                                      "into the absorber")
            elif f.type == "PeriodicCondition":
                around |= self._pick(what, f.selections.get(""), 2)
                self.report.converted(what, "the layers go on without end along their sides")
            elif f.type not in ("", "WaveEquationElectric"):
                raise _Refused(f"a feature of the type {f.type} in the wave before the bodies")
        if len(lit) != 1:
            raise _Refused(f"{len(lit)} ports for plane waves are excited, and it takes one")
        axis, low, _ = self._flat(lit[0][1])
        if axis != 2:
            raise _Refused("its ports for plane waves do not lie across z")
        ends = set().union(*(k for s in range(4) for k in self.flush[s].values()))
        if not ends <= around:
            raise _Refused("a wave through layers takes periodic conditions on all four sides of them")
        solved = self._pick(f"physics {first.name}", first.selections.get(""), 3, set(range(len(
            self.shape.domains)))) - self.layers
        media = self._without_bodies(solved)
        for k, d in near.items():
            inside = [i for i in d if i in solved]
            if len(inside) == 2 and media[inside[0]] != media[inside[1]]:
                lo, hi = bodies.extent(self.shape, 2, [k])
                if hi[axis] - lo[axis] > self.near:
                    raise _Refused("the wave before the bodies passes something other than layers across z")
        for i in {i for k in ends for i in near[k] if i in solved}:
            if i in self.metal or media[i] != self._made_of(self.medium.get(i, "air")):
                raise _Refused("the layers of the wave before the bodies are not those around the bodies")
        side = int(abs(low[axis] - self.high[axis]) < abs(low[axis] - self.low[axis]))
        self.report.converted(f"physics {first.name}", "the wave in the layers without the bodies, which "
                              "OpenEM has by itself from the layers among the objects")
        return {"axis": "xyz"[axis], "direction": "+-"[side], **self._incidence(lit[0][0], bool(side))}

    def _made_of(self, name) -> tuple:
        return tuple(sorted(self.materials.get(name, {"permittivity": 1.0}).items()))

    def _without_bodies(self, solved: set) -> dict:
        """What the domains are made of for the first of two physics, as :meth:`_made_of` gives it."""
        keep = self.physics, self.materials, self.skins, self.report
        self.physics, self.materials, self.report = self.first, {}, Report()
        try:
            media = self._media()
            if self.report.missing or any(self._metal(media.get(i, "air")) for i in solved):
                raise _Refused("the wave before the bodies passes a medium that is not taken over")
            return {i: self._made_of(media.get(i, "air")) for i in solved}
        finally:
            self.physics, self.materials, self.skins, self.report = keep

    def _plane_wave(self, field) -> dict:
        """Direction and polarization of a field that is given by a formula in x, y and z."""
        m = self.names.within("1")(f"1[{self.unit}]").to("m")
        k = 2 * math.pi * self.middle / C0 * cmath.sqrt(self._densest(self.background)).real
        step = 0.3 / k                                       # far less than half a wave, in metres

        def at(*r) -> np.ndarray:
            names = self.at(self.middle, **{a: f"{float(v)!r}[m]" for a, v in zip("xyz", r)})
            return np.array([complex(names(t).number) for t in field])

        middle = (self.low + self.high) / 2 * m
        e = at(*middle)
        strong = np.abs(e) > 1e-9 * np.abs(e).max()
        if np.count_nonzero(strong) != 1:
            raise _Refused("a wave from outside whose electric field is not along x, y or z")
        pol = int(np.argmax(np.abs(e)))
        turn = [cmath.phase(at(*(middle + step * np.eye(3)[d]))[pol] / e[pol]) / step for d in range(3)]
        axis = int(np.argmax(np.abs(turn)))
        way = -np.sign(turn[axis])                           # the fields go as exp(+j omega t)
        seen = [at(*(middle + np.array(r) / k))[pol] / e[pol] * cmath.exp(1j * way * r[axis])
                for r in ((1.0, 2.0, -1.5), (-2.5, 0.7, 2.2))]
        if axis == pol or abs(abs(turn[axis]) / k - 1) > 1e-3 or max(abs(x - 1) for x in seen) > 1e-2:
            raise _Refused("a field from outside that is no plane wave along x, y or z in the medium around")
        return {"axis": "xyz"[axis], "direction": "+" if way > 0 else "-", "polarization": "xyz"[pol]}

    # -- the box around it --------------------------------------------------------------------

    def _space(self) -> None:
        """The box of the description, and what it holds beside the domains of the model."""
        shape = self.shape
        own = [i for i in range(len(shape.domains)) if i not in self.layers]
        solved = [i for i in own if i not in self.metal]
        if not solved and not self.void:
            raise ComsolError("the physics is on no domain")
        self.low, self.high = bodies.extent(shape, 3, own if self.void else solved)
        if self.void:                                        # as far as the near field of the bodies reaches
            across = [0, 1] if self.flat and not self.turned else [0, 1, 2]
            self.low[across] -= 0.5 * self._wavelength(self.band["min"])
            self.high[across] += 0.5 * self._wavelength(self.band["min"])
        size = float(np.prod(self.high - self.low))
        self.cell = self._slanted_cell(solved)
        if self.cell:
            size = self.cell.area * float(self.high[2] - self.low[2])
        levels = bodies.Levels(np.concatenate([shape.corners, [self.low, self.high]]), self.near / 100)
        levels.put(shape)
        self.levels, rest = levels, None
        self.low, self.high = np.array(levels([self.low, self.high]))
        tags = [(3, shape.domains[i]["tag"]) for i in own]
        if abs(sum(shape.domains[i]["measure"] for i in own) - size) > 1e-9 * size:
            rest = self.solids.left_over(tags, self.low, self.high)
            levels.put(rest)
        if self.cell:
            rest = self._inside_the_cell(rest, size - sum(shape.domains[i]["measure"] for i in own))
        first = len(shape.domains)
        self.cells = bodies.Cells(shape, rest)
        near = self.cells.near
        self.kind = {**{i: self.medium.get(i, "air") for i in solved}, **self.metal}
        for i in range(first, len(shape.domains)):
            if self.void:
                self.kind[i] = self.around
                solved.append(i)
                for k in (k for k in shape.domains[i]["faces"] if len(near[k]) == 1):
                    cap = self.walls and bodies.flat_axis(*bodies.extent(shape, 2, [k]), self.near) == 2
                    self.on[k] = (self.walls[0] if cap and not self.turned else "open", None)
                continue
            around = [self.on.get(k, ("", None)) for k in shape.domains[i]["faces"]]
            if "object" in shape.domains[i] and len({kind == "open" for kind, _ in around}) > 1:
                self.report.refused("the space beside the domains", "the outside of the model is open in some "
                                    "places and closed in others, and a mesh does not tell where the space "
                                    "behind them parts: bring the geometry as a STEP file")
            layer = any(j in self.layers for k in shape.domains[i]["faces"] for j in near[k])
            if layer or any(kind == "open" for kind, _ in around):
                beside = {}                                  # what it touches: in how many faces, and how large
                for k in shape.domains[i]["faces"]:
                    for j in near[k]:
                        if j in self.kind and j < first:
                            n, area = beside.get(self.kind[j], (0, 0.0))
                            beside[self.kind[j]] = n + 1, area + shape.faces[k]["measure"]
                self.kind[i] = max(beside, key=beside.get) if beside else "air"
            else:
                self.kind[i] = next((name for kind, name in around if kind == "metal"), "pec")
        self.solved = set(solved)

    def _inside_the_cell(self, rest, room: float):
        """What of the space beside the domains lies in the cell, where it has to fill the ``room`` that they
        leave. From here on the box is the rectangle that repeats with the cell."""
        def reach(d) -> np.ndarray:
            edges = {e for k in d["faces"] for e in rest.faces[k]["edges"]}
            return np.array([d["low"], d["high"]]) if "object" in d else bodies.points_of(rest, edges)
        kept = [d for d in rest.domains if self.cell.holds(reach(d)[:, :2], self.near)] if rest else []
        if abs(sum(d["measure"] for d in kept) - room) > bodies.EQUAL * room + 1e-9 * abs(
                np.prod(self.high - self.low)):
            self.report.refused("the space beside the domains", "it reaches the sides of a cell that is not "
                                "a rectangle, or a mesh does not tell which part of it lies in the cell")
        if rest:
            rest.domains = kept
        self.low[:2], self.high[:2] = self.cell.low, self.cell.high
        self.report.changed("the cell of the model", "it is not a rectangle: the description holds the one "
                            f"that repeats the same way, with {self.cell.count} of its cells, and the "
                            "diffraction orders are counted for that one. Those that the cell does not have "
                            "stay empty")
        return rest

    def _sides(self) -> None:
        """What the six sides of the box are."""
        shape, near = self.shape, self.cells.near
        flush, loose = {s: {} for s in range(6)}, {}         # loose: walls that no side of the box can be
        opened = False
        for k, d in near.items():
            kinds = [i for i in d if i in self.solved]
            layer = any(i in self.layers for i in d)
            what = "open" if layer and kinds else self.on.get(k, ("", None))[0]
            opened |= what == "open"
            at_a_side = False
            if what == "periodic" and self.cell:
                for s in range(4):
                    flush[s].setdefault(what, set()).add(k)
                continue
            if len(kinds) == 1:
                low, high = bodies.extent(shape, 2, [k])
                for axis in range(3):
                    for side, at in ((0, self.low[axis]), (1, self.high[axis])):
                        if abs(low[axis] - at) <= self.near and abs(high[axis] - at) <= self.near:
                            flush[2 * axis + side].setdefault(what, set()).add(k)
                            at_a_side = True
            if kinds and not at_a_side and what in ("pmc", "periodic"):
                f = self.on[k][1]
                loose.setdefault((what, f.tag), (f, set()))[1].add(k)
        for (what, _), (f, faces) in loose.items():
            self.report.refused(f"{self.physics.tag} {f.name}", ("a magnetic wall" if what == "pmc" else "a "
                                "periodic face") + " that is not on a side of the box around the model; "
                                + self._told(2, faces))
        self.flush, self.sides = flush, []
        self.lined = {}                                      # side -> the metal on it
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
            elif "periodic" in kinds:
                self.sides.append("periodic")
                if set(kinds) - {"periodic", ""}:
                    self.report.changed(
                        at, "a part of it is not periodic in the model, and all of it is here"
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
                    faces = {}
                    for k in kinds["metal"]:
                        faces[self.on[k][1]] = faces.get(self.on[k][1], 0.0) + shape.faces[k]["measure"]
                    self.lined[s] = max(faces, key=faces.get)
                    self.report.converted(at, f"a plate of {self.lined[s]} around the box")
                    if len(faces) > 1 or set(kinds) - {"metal", ""}:
                        self.report.changed(at, "its conductors are not all of the same material in the "
                                            f"model, and all of it is {self.lined[s]} here")

    # -- objects ------------------------------------------------------------------------------

    def _write(self) -> None:
        shape, cells, kind = self.shape, self.cells, self.kind
        volume = {}
        for i, name in kind.items():
            if not self._metal(name) and i in self.solved:
                volume[name] = volume.get(name, 0.0) + shape.domains[i]["measure"]
        self.background = max(volume, key=lambda name: (not self._by_axis(name), volume[name]))
        self._light()
        self._from_outside()
        self._from_a_side()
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
        for big, o in self._gaps(todo):
            rows.insert(next((n for n, (v, _) in enumerate(rows) if v < big), len(rows)), (big, o))
        walls, flat = self._conductors()
        for big, inward, o, _ in walls:                      # before the body it goes around, or after it
            big = big * (1 - 1e-9 if inward else 1 + 1e-9)
            place = next((n for n, (v, _) in enumerate(rows) if v <= big),
                         len(rows))
            rows.insert(place, (big, o))
        objects = [o for _, o in rows] + self._coats() + flat
        copies = self.cell.spread(objects, self.low, self.high, self.near) if self.cell else [
            (o, o) for o in objects]
        self.objects = self._distinct([o for o, _ in copies])
        for *_, wall, finer in walls:
            self.finer.update({o["name"]: finer for o, first in copies if first is wall})
        self._feeds()
        self._through()
        for s, room in self.longer.items():
            axis, side = divmod(s, 2)
            (self.low, self.high)[side][axis] += room if side else -room
        self._first_mesh()
        self._line_the_box()
        if not self.objects:                                 # one material, and its walls are the sides
            self.objects = [{"name": self.background, "shape": "box", "center": (self.low + self.high) / 2,
                             "size": self.high - self.low, "material": self.background}]
        self.objects = [_tidy(o) for o in self.objects]

    def _gaps(self, todo: dict) -> list:
        """``(volume, object)`` for the gap in a conductor that a port goes around as a strip. Where the model
        has no space inside the strip, the conductors on both sides of it are one body with the gap."""
        self._lids()
        out = []
        for f, what in self.fed:
            faces = {k for k, (kind, g) in self.on.items() if g is f and kind == "port"}
            if not faces or f.get("PortType") not in ROUND_PORTS:
                continue
            low, high = bodies.extent(self.shape, 2, faces)
            if bodies.flat_axis(low, high, self.near) is not None:
                continue
            try:
                n = self._along(f, faces)
            except _Refused:
                continue                                     # told where the ports are made
            middle, long = float(low[n] + high[n]) / 2, float(high[n] - low[n])
            for i in set.intersection(*(set(self.cells.near[k]) for k in faces)):
                if i not in todo or not self._metal(self.kind[i]):
                    continue
                o, domain = copy.deepcopy(todo[i][0] or {}), self.shape.domains[i]
                if o.get("shape") == "box":
                    o["center"][n], o["size"][n] = middle, long
                elif o.get("shape") == "cylinder" and o["axis"] == "xyz"[n]:
                    o["center"][n], o["length"] = middle, long
                elif o.get("shape") == "polygon" and o["axis"] == "xyz"[n]:
                    o["range"] = [float(low[n]), float(high[n])]
                else:
                    self.report.refused(
                        what, "a strip around a gap in a conductor that is not a straight rod along the "
                        "voltage: draw its two ends as domains of their own")
                    continue
                ends = bodies.extent(self.shape, 2, domain["faces"])
                share = long / float(ends[1][n] - ends[0][n])
                out.append((share * domain["measure"], {"name": "gap", **o, "material": "air"}))
        return out

    def _lids(self) -> None:
        """A port around a rod becomes a source that fills the rod, and a source needs a conductor at both of
        its ends. An end that the model leaves open inside the conductor around it gets the same one."""
        shape, near = self.shape, self.cells.near
        for f, what in self.fed:
            faces = {k for k, (kind, g) in self.on.items() if g is f and kind == "port"}
            if not faces or f.get("PortType") not in ROUND_PORTS:
                continue
            low, high = bodies.extent(shape, 2, faces)
            inside = [i for i in set.intersection(*(set(near[k]) for k in faces)) if i in self.solved
                      and np.all(np.abs(np.array(shape.domains[i]["center"]) - (low + high) / 2) < self.near)
                      and shape.domains[i]["measure"] <= np.prod(high - low) * (1 + 1e-6)]
            for lid in {k for i in inside for k in shape.domains[i]["faces"]} - faces:
                if lid in self.on or any(self._metal(self.kind.get(i, "")) for i in near[lid]):
                    continue
                around = [v for k, v in self.on.items() if k in near and v[0] in ("pec", "metal")
                          and set(shape.faces[k]["edges"]) & set(shape.faces[lid]["edges"])]
                if around:
                    self.on[lid] = around[0]
                    self.report.changed(what, "an end of the rod that it goes around is open in the model "
                                        f"and closed here: the source fills the rod; {self._told(2, [lid])}")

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
            if what not in ("pec", "metal", "film") or k not in near:
                continue
            around = [i for i in near[k] if i not in self.layers]
            if not around or any(self._metal(kind[i]) for i in around if i in kind):
                continue                                     # the surface of a body of metal
            low, high = bodies.extent(shape, 2, [k])
            material = "pec" if what == "pec" else name
            axis = bodies.flat_axis(low, high, self.near)
            if axis is None and what == "film":
                self.report.refused(f"the film {name}", f"it is curved or slanted; {self._told(2, [k])}")
                continue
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
            film = "sheet_resistance" in self.materials.get(material, {})
            for o in bodies.sheets(shape, faces, axis, self.near):
                flat.append({"name": "film" if film else "metal", **o, "material": material})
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
        self.guides = {}                                     # the number of a port in the studies -> the port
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
                    number = f.get("PortName", 1 + [g for g in on if g.type == "Port"].index(f))
                    self.guides[str(number)] = p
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
            if "polarization" in p:
                told += (f"; its mode is the one of a pair with the field at {p['polarization']:g} degrees from "
                         "the first axis across the guide. The model may have it the other way round, which "
                         "turns the sign of its S-parameters")
            self.report.converted(what, f"{p['name']}; {told}")
        if self.entering and self.sources and self.ports:
            self._watched()
            return
        if len(self.driven) > 1:
            self._together(turn)
        strong = [name for name, (f, *_) in turn.items() if str(f.get("V0", "1[V]")) != "1[V]"
                  or str(f.get("Pin", "1[W]")) not in ("1[W]", "1[W/m]")]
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
                f"{names} are driven one after the other, since the file does not say which way the "
                "fields of their modes point against each other: add their fields with the amplitudes "
                "of the model, or drive them in one run with the signs you find there",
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
        """The edges on the outline of a group of faces that lie on a conductor: in the outline of one of its
        faces, or somewhere in the middle of one."""
        shape, near = self.shape, self.cells.near
        count = {}
        for k in faces:
            for e in shape.faces[k]["edges"]:
                count[e] = count.get(e, 0) + 1
        metal, plates = set(), []
        for k in near:
            what = self.on.get(k, ("", None))[0]
            if k not in faces and (what in ("pec", "metal") or any(
                    self._metal(self.kind[i]) for i in near[k] if i in self.kind)):
                metal |= set(shape.faces[k]["edges"])
                plates.append(k)

        def lies_on_one(e):
            p = np.array(shape.edges[e]["points"], float)
            middle = p[len(p) // 2] if len(p) > 2 else p.mean(axis=0)
            return any(self.solids.holds(shape, k, middle, self.near) for k in plates)

        return [e for e, n in count.items() if n == 1 and (e in metal or lies_on_one(e))]

    def _between(self, faces) -> tuple:
        """``(axis, low, high, turn)`` of a rectangle between two conductors: the axis from one to the other.
        A rectangle that is turned about that axis is given as it lies before the turn, in degrees."""
        points = np.concatenate([self.shape.edges[e]["points"] for k in faces
                                 for e in self.shape.faces[k]["edges"]]).astype(float)
        middle = (points.min(axis=0) + points.max(axis=0)) / 2
        *_, across = np.linalg.svd(points - middle, full_matrices=False)
        normal = across[2]
        if np.ptp((points - middle) @ normal) > self.near:
            raise _Refused("its faces do not lie in one plane")
        flat = np.abs(normal) < 1e-6
        if np.count_nonzero(flat) == 2:
            return self._rectangle(faces, np.eye(3), middle, int(np.argmax(np.abs(normal)))) + (0.0,)
        if np.count_nonzero(flat) == 0:
            raise _Refused("its faces lie across none of the axes x, y and z")
        axis = int(np.argmax(flat))
        u, v = (axis + 1) % 3, (axis + 2) % 3
        # the width of the rectangle before the turn lies along u or v, whichever is nearer
        turn = math.degrees(math.atan2(-normal[u], normal[v])) % 180
        along, turn = (u, turn) if turn <= 45 else (v, turn - 90) if turn < 135 else (u, turn - 180)
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        back = np.eye(3)
        back[u, u], back[u, v], back[v, u], back[v, v] = c, s, -s, c
        voltage, low, high = self._rectangle(faces, back, middle, 3 - axis - along)
        if voltage != axis:
            raise _Refused("its voltage is not along x, y or z")
        return voltage, low, high, _round(turn, 9)

    def _rectangle(self, faces, back, middle, across: int) -> tuple:
        """``(axis of the voltage, low, high)`` of a rectangle that lies across an axis once it is turned
        ``back`` about its middle."""
        def place(e):
            return (np.array(self.shape.edges[e]["points"], float) - middle) @ back.T + middle

        points = np.concatenate([place(e) for k in faces for e in self.shape.faces[k]["edges"]])
        low, high = points.min(axis=0), points.max(axis=0)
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
                p = place(e)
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
        kind, turn = f.get("PortType", "Uniform"), 0.0
        if kind == "Uniform" and self.turned:
            return self._end_of_a_line(f, what, faces)
        if kind == "Uniform":
            axis, low, high, turn = self._between(faces)
        elif kind in ROUND_PORTS:
            axis = self._along(f, faces)
            low, high = bodies.extent(self.shape, 2, faces)
            if bodies.flat_axis(low, high, self.near) is None:
                middle, half = (low + high) / 2, (high - low) / 2 / math.sqrt(2)
                beside = [j for k in faces for j in self.cells.near[k] if j in self.solved]
                filled = any(np.all(np.abs(np.array(self.shape.domains[j]["center"]) - middle) < self.near)
                             and self.shape.domains[j]["measure"] < np.prod(high - low) for j in beside)
                if not filled:                               # one body of metal, which goes through the gap
                    self.objects.append({
                        "name": f"gap of {self._port_name(f)}", "shape": "box", "center": _clean(middle),
                        "size": _clean(high - low), "material": self.kind[beside[0]]})
                half[axis] = (high[axis] - low[axis]) / 2
                low, high = middle - half, middle + half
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
                "voltage_axis": "xyz"[axis], "impedance": self._resistance(f),
                **({"turn": turn} if turn else {})}

    def _end_of_a_line(self, f, what, faces) -> dict:
        """A lumped port between two conductors around the axis that a plane is turned about: the end of a
        coaxial line, whose only wave without a cut-off has the field of such a port."""
        shape = self.shape
        axis, *_ = self._flat(faces)
        points = bodies.points_of(shape, {e for k in faces for e in shape.faces[k]["edges"]})
        radius = np.linalg.norm(points[:, :2], axis=1)
        inner, outer = float(radius.min()), float(radius.max())
        # the description may hold a quarter of the body
        whole = math.pi * (outer**2 - inner**2)
        share = sum(shape.faces[k]["measure"] for k in faces) / whole
        beside = [[self.kind[i] for i in self.cells.near[k] if i in self.solved] for k in faces]
        media = {kind for near in beside for kind in near}
        given = [self.materials.get(kind, {}).get(k, 1.0) for kind in media
                 for k in ("permittivity", "permeability")]
        ring = min(abs(share - part) for part in (0.25, 1)) <= bodies.EQUAL
        if axis != 2 or inner <= self.near or not ring or any(len(near) != 1 for near in beside):
            raise _Refused("it is not the ring between two conductors at the end of a coaxial line")
        if len(given) != 2 or not all(isinstance(v, (int, float)) for v in given):
            raise _Refused("the line that ends in it is not filled with one medium")
        port = self._wave(f, faces)
        own = 4e-7 * math.pi * C0 / (2 * math.pi) * math.log(outer / inner) * math.sqrt(given[1] / given[0])
        if abs(port["impedance"] / own - 1) > 1e-3:
            self.report.changed(what, f"its S-parameters count against the {own:.4g} ohm of the line itself, "
                                f"and in the model against {port['impedance']:.4g} ohm")
        port["impedance"] = _round(own, 6)
        return port

    def _along(self, f, faces) -> int:
        """The axis of the voltage of a port around a rod: given by the file, or from one end of a via to the
        other."""
        if f.get("PortType") == "Via":
            ends = {bodies.flat_axis(p.min(axis=0), p.max(axis=0), self.near)
                    for p in map(np.array, bodies.loops(self.shape, faces))}
            toward = [float(ends == {axis}) for axis in range(3)]
        else:
            toward = [abs(self.number(t)) for t in f.get("ahPort", [0, 0, 0])]
        if sorted(toward)[:2] != [0, 0] or not max(toward):
            raise _Refused("the direction of its voltage is not along x, y or z")
        return toward.index(max(toward))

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
        axis, low, high, turn = self._between(faces)
        if turn:
            raise _Refused("its faces do not lie across x, y or z")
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
        # the wall ends where the model has a corner close by, which would leave a very thin cell between them
        for level in back * (self.shape.corners[:, axis] - at) - gap:
            if abs(level - gap) < gap / 2:
                wall = float(level)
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
            f"{self.unit} between its inner conductor and the end, so the phase of its S-parameters can "
            "differ by that of a wave over this length, there and back",
        )
        return {"name": name, "center": _clean(center), "size": _clean(size), "voltage_axis": "xyz"[axis],
                "impedance": self._resistance(f)}

    def _wave(self, f, faces) -> dict:
        axis, low, high = self._flat(faces)
        side = 0 if abs(low[axis] - self.low[axis]) <= self.near else 1 if abs(
            low[axis] - self.high[axis]) <= self.near else None
        mode = [f.get(k) for k in ("PortModeNumber", "RectModeNumber", "modeNumber") if f.get(k) is not None]
        if mode and str(mode[0]) not in ("1", "10"):
            raise _Refused(f"its mode {mode[0]}")
        port = {"name": self._port_name(f), "type": "wave", "center": _clean((low + high) / 2),
                "size": _clean(high - low), "impedance": self._resistance(f)}
        if side is None:
            if list(f.features("CircularPortReferenceAxis")):
                raise _Refused("the direction of its field is given, and it lies inside the model")
            return {**port, "direction": self._guide_at(faces, axis), "closed": True}
        for k in self.flush[2 * axis + side].get("", ()):
            if k not in faces:
                raise _Refused("the side it lies on is not closed around it")
        port["direction"] = "+-"[side]
        for line in f.features("CircularPortReferenceAxis"):         # from one of its two points to the other
            points = sorted(self._pick(f"{f.name} {line.name}", line.selections.get(""), 0))
            if len(points) != 2:
                raise _Refused(f"{len(points)} points for the direction of its field, and it takes two")
            along = np.delete(np.subtract(*self.shape.corners[points[::-1]]), axis)
            port["polarization"] = _round(math.degrees(math.atan2(along[1], along[0])), 9) % 180.0
        return port

    def _fine_enough(self, out: dict) -> None:
        """As many cells at narrow strips and gaps as the builder asks for in its warnings, and time enough to
        tell the frequencies of the study apart: a resonance as narrow as the step between them has faded to
        exp(-2 pi) after RINGS / step. At a single frequency nothing tells how long the model rings, and the
        limit is PERIODS."""
        from openem import spec
        mesh, built, first = out["mesh"], None, 0
        for _ in range(MESH_ROUNDS):
            try:
                built = spec.build(out)
            except ValueError as error:                      # too many cells, for one
                self.report.remark(f"the mesh is not ready: {error}")
                return
            first = first or math.prod(built.sim.grid.num_cells)
            before, cells = json.dumps(mesh), mesh.setdefault("min_cells", {})
            for name, three in built.mesh_asks.get("min_cells", {}).items():
                cells[name] = [max(a, b) for a, b in zip(three, cells.get(name, three))]
                self.narrow += (name,) if name not in self.narrow else ()
            for name, step in built.mesh_asks.get("max_step", {}).items():
                mesh.setdefault("max_step", {})[name] = step
                self.narrow += (name,) if name not in self.narrow else ()
            if "gap_cells" in built.mesh_asks:
                mesh["gap_cells"] = built.mesh_asks["gap_cells"]
            if not cells:
                del mesh["min_cells"]
            if json.dumps(mesh) == before:
                break
        if built.side_asks:
            out["boundaries"].update(built.side_asks)
            at = [a + "-+"[i] for a, pair in built.side_asks.items() for i in (0, 1) if pair[i] == "slow_absorber"]
            self.report.remark(f"the sides {', '.join(at)} are a \"slow_absorber\": a film of metal thinner than "
                               f"{films.THIN:g} skin depths or a crystal leaves there, and its waves can "
                               "grow in any other")
        if self.narrow:
            n = built.sim.grid.num_cells
            more = f", {first / 1e6:.2g} before the warnings on its mesh were followed" * (math.prod(n) != first)
            self.report.remark(f"with the finer cells at {', '.join(map(repr, self.narrow))} the model has "
                               f"{math.prod(n) / 1e6:.2g} million cells ({n[0]} x {n[1]} x {n[2]}){more}")
        band, rings = out["frequency"], "resonances" not in out and "modes" not in out
        if rings and band["points"] > 1:
            step = (band["max"] - band["min"]) / (band["points"] - 1) * 1e9
            time = min(RINGS / step, (spec.MOST_STEPS - 2) * built.sim.dt)
            if time > built.sim.run_time:
                out["run"] = {"time": _round(time)}
                self.report.remark(f"the run may take {time * 1e9:.4g} ns, {RINGS:g} periods of the step between "
                                   "the frequencies of the study, so that resonances as narrow as this step "
                                   "fade. It ends earlier where the field has faded")
        self._finer_all_over(out, built)
        if rings and band["points"] == 1:                    # after the choice of cells, which counts steps
            time = min(PERIODS / band["max"] * 1e-9,
                       (spec.MOST_STEPS - 2) * built.sim.dt / max(FINER, default=1))
            if time > built.sim.run_time:
                out["run"] = {"time": _round(time)}
                self.report.remark(f"the run may take {time * 1e9:.4g} ns, {time * band['max'] * 1e9:.0f} "
                                   "periods, because the file does not say how long the model rings. It ends "
                                   "earlier where the field has faded")

    def _finer_all_over(self, out: dict, built) -> None:
        """Smaller cells everywhere in a model that stays quick to run with them, see :data:`FINER`."""
        from openem import spec

        def work(built) -> float:
            sim, runs = built.sim, 1 if built.feeds else max(1, len(built.drive))
            time = float(out.get("run", {}).get("time", sim.run_time))
            return math.prod(sim.grid.num_cells) * time / sim.dt * runs

        for r in FINER:
            if work(built) * r ** 3 > self.work:             # the cells of a plane, and the steps
                continue
            mesh = dict(out["mesh"], cells_per_wavelength=_round(out["mesh"]["cells_per_wavelength"] * r))
            for key, change in (("min_cells", lambda v: math.ceil(v * r)),
                                ("max_step", lambda v: _round(v / r, 3))):
                if key in mesh:
                    mesh[key] = {
                        name: [change(v) for v in three] if isinstance(three, list) else change(three)
                        for name, three in mesh[key].items()
                    }
            if isinstance(mesh.get("gap_cells"), int):
                mesh["gap_cells"] = math.ceil(mesh["gap_cells"] * r)
            try:
                finer = spec.build({**out, "mesh": mesh})
            except ValueError:                               # too many cells, for one
                continue
            if work(finer) <= self.work:
                out["mesh"], n, was = mesh, finer.sim.grid.num_cells, built.sim.grid.num_cells
                self.report.remark(f"the model is small, so its cells are {r:g} times finer than usual: "
                                   f"{math.prod(n) / 1e6:.2g} million ({n[0]} x {n[1]} x {n[2]}), "
                                   f"{math.prod(was) / 1e6:.2g} otherwise. For a first quick run convert it "
                                   "with --quick (work=0 in Python), which leaves the usual cells")
                return

    def _modes_meant(self, out: dict) -> None:
        """Takes the mode of a wave port that the study looks for near an index. Where that is not the mode
        that counting from the highest index gives, the port names its index. A study that gives no index
        means the highest one there is, and is refused where that lies above the one that counting gives: a
        wave bound to a metal, of which there may be several."""
        study, built = _studied(self.model), None
        for f in study.features("BoundaryModeAnalysis") if study else ():
            what, near = f"study {study.tag}, {f.name}", f.get("shift")
            port = self.guides.get(str(f.get("PortName", "1")))
            if port is None:
                continue
            if str(f.get("shiftactive", "on")).lower() in ("off", "false"):
                near = None
            from openem import em, spec, waveports
            try:
                given = self.names.within("1", freq="1[Hz]")(f.get("modeFreq", f"{self.middle!r}[Hz]"))
                freq = given.to("Hz") if any(given.dim) else given.number
                if near is not None:
                    near = self.at(freq)(near).number.real
                    if f.get("transform") == "outofplanewavenumber":
                        near *= C0 / (2 * np.pi * freq)
                built = built or spec.build(out)
                guide = next(p for p in built.ports if p.name == port["name"])
                _, (first,) = waveports.modes_at(built.sim, guide, [freq], em.ModeSpec(num_modes=1))
                usual = float(first.n_eff[0].real)
                found = _propagating(built.sim, guide, freq, near or HIGHER * usual)
            except (ExpressionError, ValueError) as error:
                self.report.changed(what, "the port takes the mode of the highest index: the one that the "
                                          f"study looks for could not be worked out ({error})")
                continue
            index, rule = found.n_eff.real, f.get("eigwhich", "lm")
            if near is None:
                if index.max() > usual + SAME_INDEX:
                    self.report.refused(what, f"the file does not say which mode the port {port['name']} "
                                              "means. Those found have the indices "
                                              + ", ".join(f"{n:.4f}" for n in np.sort(index)[::-1]))
                continue
            index = {"lr": index[index > near], "sr": index[index < near]}.get(rule, index)
            if rule not in ("lm", "lr", "sr") or not index.size:
                self.report.refused(what, f"no mode of the port {port['name']} is the one that it looks for "
                                          f"near the index {near:.4g}; those found have "
                                          + ", ".join(f"{n:.4f}" for n in found.n_eff.real))
                continue
            index = float(index[np.argmin(np.abs(index - near))])
            told = f"the mode of the port {port['name']} with the index {index:.4f} at {freq / 1e9:.5g} GHz"
            if abs(index - usual) > SAME_INDEX:
                port["near_index"] = _round(index, 6)
                told += f", named by its index: the first one that counting gives has {usual:.4f}"
            self.report.converted(what, told)

    def _guide_at(self, faces, axis: int) -> str:
        """Which way along ``axis`` the guide of a port inside the model leads: where conductors stand on the
        outline of the port. Those in its own plane and the sides of the model are no walls of a guide."""
        shape, walls = self.shape, set()
        rim = {e for k in faces for e in shape.faces[k]["edges"]}
        here = bodies.extent(shape, 2, faces)[0][axis]
        for k, d in shape.sides().items():
            if k in faces or not rim & set(shape.faces[k]["edges"]):
                continue
            conducts = self.on.get(k, ("", None))[0] in ("pec", "metal") or any(i in self.metal for i in d)
            low, high = bodies.extent(shape, 2, [k])
            side = any(high[a] - low[a] <= self.near and min(abs(low[a] - self.low[a]), abs(
                high[a] - self.high[a])) <= self.near for a in range(3))
            if conducts and not side and high[axis] - low[axis] > self.near:
                walls |= {"+"} if high[axis] - here > self.near else {"-"}
        if len(walls) != 1:
            raise _Refused("a port inside the model, and the walls around it do not show on which side its "
                           "guide lies")
        return walls.pop()

    # -- the ends and the mesh ----------------------------------------------------------------

    def _through(self) -> None:
        """Objects that end at an open side go on through the absorber, and into the next cell where that side
        is periodic. Where a wave port is, the builder of the description sees to it."""
        for s, kind in enumerate(self.sides):
            if kind not in ("pml", "periodic") or "wave" in self.flush[s] and self.ports:
                continue
            axis, side = divmod(s, 2)
            at, more = (self.low, self.high)[side][axis], float(self.high[axis] - self.low[axis])
            more += 2 * self.longer.get(s, 0.0)
            for o in self.objects:
                _longer(o, axis, side, at, more, self.near)

    def _line_the_box(self) -> None:
        """Plates of metal around the box where its sides are a metal with a loss: a wall of the domain has
        none."""
        thick = min(self._wavelength() / CELLS_PER_WAVELENGTH, float(max(self.high - self.low)) / 10)
        thick = _round(thick, 3)
        inner = self.low.copy(), self.high.copy()
        for s in self.lined:
            axis, side = divmod(s, 2)
            (self.low, self.high)[side][axis] += thick if side else -thick
        plates = []
        for s, material in self.lined.items():
            axis, side = divmod(s, 2)
            low, high = self.low.copy(), self.high.copy()
            (high, low)[side][axis] = inner[side][axis]
            plates.append({"name": f"wall {SIDES[s]}", "shape": "box", "center": _clean((low + high) / 2),
                           "size": _clean(high - low), "material": material})
        self.objects = self._distinct(plates + self.objects)

    def _round_wall(self, i: int) -> bool:
        """Whether an object gives metal a round or slanted surface: as a body of metal, or as the hole that it
        cuts into one before it. In steps, the wall of a round cavity stands up to half a cell too far out."""
        from openem.spec import bounds
        o = self.objects[i]
        if o["shape"] not in ("cylinder", "sphere", "mesh", "polygon") or not bodies_thick(o):
            return False
        if self._metal(o["material"]):
            return True
        if o["shape"] == "polygon" and not any(map(self._slanted, [o["vertices"], *o.get("holes", ())])):
            return False
        low, high = bounds(o)
        return self._metal(self.background) or any(
            self._metal(q["material"]) and np.all(bounds(q)[0] <= low + self.near)
            and np.all(bounds(q)[1] >= high - self.near) for q in self.objects[:i])

    def _slanted(self, uv) -> bool:
        """Whether an outline has a side that does not lie along an axis."""
        uv = np.array(uv)
        return bool(np.any(np.abs(np.roll(uv, -1, axis=0) - uv).min(axis=1) > self.near))

    def _wavelength(self, ghz: float | None = None) -> float:
        """That in free space at a frequency, by default the shortest one, in the unit of the drawing."""
        return C0 / ((ghz or self.band["max"]) * 1e9) / self.names.within("1")(f"1[{self.unit}]").to("m")

    def _by_axis(self, name: str) -> bool:
        """Whether a material has a permittivity for each axis."""
        return isinstance(self.materials.get(name, {}).get("permittivity"), list)

    def _densest(self, name: str) -> float:
        """The permittivity of a material, the largest one where it has one for each axis, or a table."""
        p = self.materials.get(name, {})
        return max([row[1] for row in p.get("permittivity_table", ())] or _list(p.get("permittivity", 1.0)))

    def _first_mesh(self) -> None:
        """Cells across what is thin against the wavelength."""
        cell = self._wavelength() / CELLS_PER_WAVELENGTH
        for o in self.objects:
            eps = self._densest(o["material"])
            if self._metal(o["material"]) and o["shape"] == "mesh" and o["name"] not in self.finer:
                step = bodies.depth(o)                       # half the radius of a wire, half of a plate
                if 2 * step < cell:                          # the grid has no line of its own inside it
                    self.finer[o["name"]] = step = _round(step, 3)
                    self.narrow += (o["name"],)
                    self.report.remark(f"the cells at {o['name']!r} are at most {step:g} {self.unit}, its volume "
                                       "over its surface: four across a wire, two across a plate")
            if "sheet_resistance" in self.materials.get(o["material"], {}):
                self._cells_of_a_film(o, cell)
                continue
            if self._metal(o["material"]) and o["shape"] != "mesh" and o["name"] not in self.finer:
                self._cells_at_round_metal(o, cell)
            if self._metal(o["material"]) and o["shape"] == "polygon" and o["range"][0] == o["range"][1]:
                # the builder looks after the sides along x, y and z
                step = bodies.slender([o["vertices"], *o.get("holes", ())], self.near) / CELLS_ACROSS
                if step < cell:
                    self.finer[o["name"]] = step = _round(step, 3)
                    self.narrow += (o["name"],)
                    self.report.remark(f"the cells at {o['name']!r} are at most {step:g} {self.unit}, {CELLS_ACROSS} "
                                       "across its width or that of a slot in it")
            if self._metal(o["material"]) and o["shape"] != "mesh" and o["name"] not in self.finer and 0 in _sizes(o):
                self._cells_over_a_strip(o, cell)
                self._cells_between_steps(o, cell)
                self._cells_of_a_small_sheet(o, cell)
            if self._metal(o["material"]) or o["shape"] == "mesh" or eps < 1:
                continue                     # below 1 a description has small cells of its own
            lam = self._wavelength() / math.sqrt(eps)
            size = _sizes(o)
            thin = [CELLS_ACROSS if s < CELLS_ACROSS * lam / CELLS_PER_WAVELENGTH else 0 for s in size]
            if self.flat and not self.turned:
                thin[2] = 0  # nothing changes along the depth of a plane model
            if any(thin):
                self.across[o["name"]] = thin

    def _cells_at_round_metal(self, o: dict, cell: float) -> None:
        """Cells across a body of metal with round or slanted sides, or across such a hole in it, and as many along
        it where it ends inside the model. A post with flat sides counts as a round one: what it does to the
        field around it depends on its thickness too, and the grid has lines at its sides only."""
        size, outlines = _sizes(o), [o["vertices"], *o.get("holes", ())] if o["shape"] == "polygon" else []
        thin, wide, long = sorted(size)
        post = o["shape"] in ("box", "polygon") and wide < min(cell, long / 3)
        if thin == 0 or o["shape"] == "box" and not post:
            return
        widths = [float(np.ptp(np.array(uv), axis=0).min()) for uv in outlines if self._slanted(uv)]
        if post:
            widths.append(thin)
        elif o["shape"] != "polygon":
            widths = [2 * o["radius"]]
        step = max(min(widths, default=np.inf), cell) / CELLS_ACROSS_ROUND
        if step < cell:
            through = [d for d in range(3) if size[d] >= (self.high - self.low)[d] - self.near]
            self.finer[o["name"]] = [_round(cell if d in through else step, 3) for d in range(3)]
            self.narrow += (o["name"],)

    def _cells_over_a_strip(self, o: dict, cell: float) -> None:
        """Cells above and below a narrow strip, whose field reaches about as far as it is wide. The builder asks
        for those across it, and for these where a ground plane is near."""
        size = _sizes(o)
        axis = size.index(0.0)
        plane = [s for d, s in enumerate(size) if d != axis]
        width = bodies.strip(o["vertices"], self.near) if o["shape"] == "polygon" else min(plane) if (
            o["shape"] == "box" and bodies.SLENDER * min(plane) < max(plane)) else np.inf
        if width / CELLS_ACROSS < cell:
            self.finer[o["name"]] = [_round(width / CELLS_ACROSS if d == axis else cell, 3) for d in range(3)]
            self.narrow += (o["name"],)

    def _cells_of_a_small_sheet(self, o: dict, cell: float) -> None:
        """Cells across a sheet that is small against the wavelength both ways, as a capacitor is: its charge
        crowds at its edges, which a cell of the wave is too coarse for. As for a rod, no cells smaller than an
        eighth of that one."""
        size = _sizes(o)
        plane = [d for d in range(3) if size[d]]
        if len(plane) == 2 and max(size) < SMALL_SHEET * cell * CELLS_PER_WAVELENGTH:
            steps = self.finer.setdefault(o["name"], [_round(s or cell, 3) for s in size])
            for d in plane:
                steps[d] = min(steps[d], _round(max(size[d], cell) / CELLS_ACROSS_ROUND, 3))
            self.narrow += (o["name"],) if o["name"] not in self.narrow else ()

    def _cells_between_steps(self, o: dict, cell: float) -> None:
        """Cells across the parts of a sheet that gets wider and narrower in steps. The narrow part of a line
        begins on the grid at the last line of the wide one, so with cells half as large as its parts are long
        the frequencies of a filter come out 5 % low. What is narrower than a cell is left to the builder."""
        from openem.spec import bounds
        if o["shape"] != "polygon" or len(bodies.straight(o["vertices"])) <= 4 or bodies.slender(
                [o["vertices"], *o.get("holes", ())], self.near) < np.inf:
            return
        low, high = bounds(o)
        free = cell
        for other in self.objects:                           # the cells of the densest medium at the sheet
            lo, hi = bounds(other)
            if np.all(lo <= high + self.near) and np.all(hi >= low - self.near):
                eps = self._densest(other["material"])
                cell = min(cell, self._wavelength() / CELLS_PER_WAVELENGTH / math.sqrt(max(eps, 1.0)))
        plane = [d for d in range(3) if d != "xyz".index(o["axis"])]
        for d, width in zip(plane, (bodies.shortest(o["vertices"], i) for i in (0, 1))):
            if cell < width < CELLS_ACROSS * cell:
                steps = self.finer.setdefault(o["name"], [_round(s or free, 3) for s in high - low])
                steps[d] = min(steps[d], _round(width / CELLS_ACROSS, 3))
                self.narrow += (o["name"],) if o["name"] not in self.narrow else ()

    def _cells_of_a_film(self, o: dict, cell: float) -> None:
        """Cells across the narrowest part of a film that ends inside the model: what flows along its edge has
        half a cell more room on the grid than it is drawn with."""
        size = _sizes(o)
        axis = size.index(0.0)
        plane = [d for d in range(3) if d != axis and not (self.flat and not self.turned and d == 2)]
        if all(size[d] >= (self.high - self.low)[d] - self.near for d in plane) and o["shape"] == "box":
            return                                           # without an edge
        u, v = (size[d] / 2 for d in range(3) if d != axis)
        outline = o["vertices"] if o["shape"] == "polygon" else [(-u, -v), (u, -v), (u, v), (-u, v)]
        step = bodies.narrowest(outline, self.near) / CELLS_ACROSS
        cell /= math.sqrt(self._densest(self.background))
        if step < cell:
            self.finer[o["name"]] = [_round(step if d in plane else cell, 3) for d in range(3)]
            self.narrow += (o["name"],)
            self.report.remark(f"the cells at {o['name']!r} are at most {step:.3g} {self.unit}, {CELLS_ACROSS} "
                               "across its narrowest part")


class _Refused(Exception):
    """A port or an element that cannot be taken over. Its message goes into the report."""


def _propagating(sim, port, freq: float, near: float):
    """The modes of a wave port nearest to an effective index: :data:`MODES_NEAR` of them, or fewer where the
    solver does not find as many that travel."""
    from openem import em, waveports
    for number in (MODES_NEAR, 4, 2, 1):
        try:
            spec = em.ModeSpec(num_modes=number, target_neff=near)
            return waveports.modes_at(sim, port, [freq], spec)[1][0]
        except ValueError:
            if number == 1:
                raise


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


def _pointing(wave: dict) -> str:
    """Where the electric field of a plane wave of a description points, in a few words."""
    way = wave["polarization"]
    return {"p": "in the plane of incidence", "s": "across the plane of incidence"}.get(
        way, f"along {way}" if way in "xyz" else f"turning to the {way}")


def _tilted(wave: dict) -> str:
    """How a plane wave of a description arrives at an angle, in a few words; empty for one head on."""
    if "angle" not in wave:
        return ""
    towards = wave["towards"]
    if not isinstance(towards, str):
        first, second = (a for a in "xyz" if a != wave["axis"])
        towards = f"{towards:g} degrees from {first} to {second}"
    return f"at {wave['angle']:g} degrees towards {towards}"


def _field_of_its_own(f: Node) -> bool:
    """Whether a port is given the electric field on it, in place of a mode of its guide."""
    return f.type == "Port" and f.get("PortType", "UserDefined") == "UserDefined" and any(
        str(t).strip() not in ("0", "0.0", "") for t in _list(f.get("E0", [])))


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


def _step(x: float, location: float, smooth: float, smoothactive: bool, **ends) -> float:
    """A step between two values, over a zone around its place with a second derivative that goes through."""
    u = (x - location) / smooth + 0.5 if smoothactive and smooth > 0 else float(x >= location)
    u = min(max(u, 0.0), 1.0)
    return ends["from"] + (ends["to"] - ends["from"]) * u ** 3 * (10 - 15 * u + 6 * u * u)


def _rectangle(x: float, lower: float, upper: float, amplitude: float, **smooth) -> float:
    rise = {"from": 0.0, "to": amplitude, **smooth}
    return _step(x, lower, **rise) - _step(x, upper, **rise)


def _bell(x: float, location: float, sigma: float, normalization: str, integral: float, peak: float) -> float:
    most = peak if normalization == "peak" else integral / (sigma * math.sqrt(2 * math.pi))
    return most * math.exp(-((x - location) / sigma) ** 2 / 2)


#: The functions of a model that are shapes with a few numbers, and what these are where the file is silent.
SHAPES = {
    "Step": (_step, {"location": 0.0, "from": 0.0, "to": 1.0, "smooth": 0.1, "smoothactive": True}),
    "Rectangle": (_rectangle, {"lower": -0.5, "upper": 0.5, "amplitude": 1.0, "smooth": 0.1,
                               "smoothactive": True}),
    "GaussianPulse": (_bell, {"location": 0.0, "sigma": 1.0, "normalization": "integral", "integral": 1.0,
                              "peak": 1.0}),
}


def _words(text) -> set:
    """The names in an expression."""
    return set(re.findall(r"[^\W\d][\w.]*", str(text)))


def _settings(node: Node):
    """All that is set on a feature and on those below it."""
    yield from node.settings.values()
    for rows in node.lists.values():
        for below in rows.values():
            yield from _settings(below)


def _list(v) -> list:
    return list(v) if isinstance(v, (list, tuple)) else [v]
