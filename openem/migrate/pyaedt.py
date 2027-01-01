# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""PyAEDT scripts as the records of an HFSS design.

The script is read as data and never run (:mod:`openem.migrate.script`). The calls that draw, assign, set up
and sweep are turned into records here; those that only solve, plot or save are left out; every other call to
the program is reported as not supported, with its line. What only the running program knows, such as the
middle of a face of a body that was united, is unknown here, and a call that needs it is reported too."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .expressions import ExpressionError, Names
from .hfss_design import Condition, Design, Place, Setup, Step
from .layout import Layout
from .report import Report
from .script import Call, Module, Script, ScriptError, Thing, Unknown, _wild

#: What the arguments were called before, and are called now.
RENAMED = {"position": "origin", "position_list": "points", "dimensions_list": "sizes",
           "dimension_list": "sizes", "matname": "material", "cs_axis": "orientation",
           "cs_plane": "orientation", "csPlane": "orientation", "numSides": "num_sides",
           "objid": "assignment", "object_id": "assignment", "theobjects": "assignment",
           "objects": "assignment", "units": "unit", "solution_freq": "frequency",
           "freqstart": "start_frequency", "freqstop": "stop_frequency", "setupname": "name",
           "setup_name": "setup", "sweepname": "name", "portname": "name", "portnames": "name",
           "sweep_vector": "vector"}
#: Calls that solve, look at the result or keep house: they say nothing about the model.
IDLE = {"save_project", "analyze", "analyze_setup", "release_desktop", "close_desktop", "close_project",
        "plot", "validate_simple", "validate_full_design", "get_traces_for_plot", "create_scattering",
        "fit_all", "update", "create_output_variable", "get_antenna_data", "export_touchstone",
        "insert_infinite_sphere", "export_results", "logger", "odesktop", "autosave_disable",
        "autosave_enable", "set_auto_open"}
#: Parts of the program that hold results or settings of the solver, and what the report says about them.
ASIDE = {"post": "it evaluates a result", "mesh": "a grid takes the place of a mesh of tetrahedra",
         "logger": "", "desktop_class": "", "odesktop": "", "available_variations": "",
         "working_directory": "", "project_path": "", "project_file": "", "project_name": "",
         "toolkit_directory": "", "results_directory": "", "nominal_adaptive": "", "nominal_sweep": ""}
SOLUTIONS = {"modal": "driven", "terminal": "driven", "drivenmodal": "driven", "driventerminal": "driven",
             "eigenmode": "eigenmode"}
_AXES = {"x": "x", "y": "y", "z": "z", "yz": "x", "xz": "y", "zx": "y", "xy": "z", "xneg": "x", "yneg": "y",
         "zneg": "z"}


def read(path, report: Report) -> Design:
    """The design that a script draws."""
    design = Design(name=Path(path).stem)
    script = _Reader(Path(path).read_text(encoding="utf-8"), design, report)
    script.follow()
    return script.finished()


def _axis(v) -> str:
    """The axis that ``"Z"``, ``"XY"`` (the plane across it) or ``2`` stands for."""
    if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 3:
        return "xyz"[v]
    if isinstance(v, str) and v.strip().lower() in _AXES:
        return _AXES[v.strip().lower()]
    raise ScriptError(f"{v!r} is none of the axes and planes that are known")


class _Reader(Script):
    def __init__(self, text: str, design: Design, report: Report):
        super().__init__(text, self._refused)
        self.design, self.report, self.app, self.count_of = design, report, None, {}
        self.layouts = []

    def _refused(self, line: str, why: str) -> None:
        self.report.refused(line, why)

    def finished(self) -> Design:
        if self.app is None:
            raise ScriptError("the script opens no HFSS design")
        if not self.design.steps:
            raise ScriptError("the script draws nothing; what a project that it opens holds is not read")
        for s in self.app.setups:
            self.design.setups.append(s.record(self))
        return self.design

    def imported(self, path):
        last = path.split(".")
        if path.startswith(("ansys.", "pyaedt", "pyedb")):
            if last[-1] == "Hfss":
                return Call(_App.start)
            if last[-1] == "Edb":
                return Call(_Reader.layout)
            if len(last) > 1 and last[-2].lower() in ("axis", "plane", "axisdir"):
                return last[-1]
            if last[-1][:1].isupper() and last[-1].lower() not in ("axis", "plane", "axisdir"):
                return Call(lambda s, a, k: s.other(last[-1]))
            return Module(path)
        return super().imported(path)

    def other(self, name):
        self.report.refused(self.line, f"{name} is another program or a library of PyAEDT, and only the "
                            "calls to an HFSS design are read")
        return Unknown(f"{name} is not read", idle=True)

    def layout(self, a, k):
        """A new layout. What one of that name held before the script is not read."""
        self.layouts.append(Layout())
        self.report.remark("the script draws a layout: what its file held before the script is not read")
        return self.layouts[-1]

    def idle(self, node, names):
        return getattr(node.func, "attr", "") in IDLE

    # -- arguments ----------------------------------------------------------------------------

    def bind(self, a, k, words: str) -> dict:
        """The arguments of a call by name. ``words``: the names in their order, those that may be left out
        with a ``?``. An argument that is not known by name is an error, and so is an unknown value."""
        order = [w.rstrip("?") for w in words.split()]
        k = {(n if n in order else RENAMED.get(n, n)): v for n, v in k.items()}
        if len(a) > len(order):
            raise ScriptError("more arguments than are known")
        for n, v in zip(order, a):
            if n in k:
                raise ScriptError(f"{n} is given twice")
            k[n] = v
        if more := [n for n in k if n not in order]:
            raise ScriptError(f"its argument {', '.join(more)} is not known")
        if lack := [w for w in words.split() if not w.endswith("?") and w not in k]:
            raise ScriptError(f"it lacks {', '.join(lack)}")
        for n, v in k.items():
            if u := _wild(v):
                raise ScriptError(f"its {n} is not known: {u.why}")
        return {n: k.get(n) for n in order}

    def names_of(self, v) -> list:
        """The names of the bodies that an argument means."""
        out = []
        for x in v if isinstance(v, (list, tuple)) else [v]:
            name = x.name if isinstance(x, _Body) else x
            if not isinstance(name, str):
                raise ScriptError("it does not name a body")
            if name not in self.design.made_of:
                raise ScriptError(f"there is no body {name!r}")
            out.append(name)
        if not out:
            raise ScriptError("it names no body")
        return out

    def places(self, v) -> list:
        """The bodies and faces that an argument means."""
        return [x.place if isinstance(x, _Face) else Place(self.names_of(x)[0])
                for x in (v if isinstance(v, (list, tuple)) else [v])]

    def new(self, wanted, kind: str) -> str:
        """A name that no body has yet: HFSS numbers the second one of a name."""
        if wanted is not None and not isinstance(wanted, str):
            raise ScriptError("its name is no text")
        name = wanted or kind
        if not wanted or name in self.design.made_of:
            while True:
                self.count_of[name] = n = self.count_of.get(name, 0) + 1
                if f"{name}_{n}" not in self.design.made_of:
                    name = f"{name}_{n}"
                    break
        return name

    def step(self, kind: str, body: str, **args) -> None:
        self.design.steps.append(Step(kind, body, args, self.line))

    def drawn(self, kind: str, wanted, material, **args) -> _Body:
        name = self.new(wanted, kind)
        self.design.made_of[name] = material or "vacuum"
        self.step(kind, name, **args)
        return _Body(name)


def _point(v, n=3) -> list:
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise ScriptError(f"{n} numbers are needed, and not {v!r}")
    return list(v)


class _App(Thing):
    """``Hfss(...)``."""

    def __init__(self):
        self.setups, self.modeler, self.vars = [], _Modeler(), _Variables()

    @classmethod
    def start(cls, s: _Reader, a, k):
        if s.app is not None:
            raise ScriptError("a second design, and only one is read")
        s.app = cls()
        given = dict(zip(("project", "design", "solution_type"), a), **k)
        kind = given.get("solution_type", given.get("solution"))
        if kind is not None:
            s.app.set(s, "solution_type", kind)
        if given.get("project", given.get("projectname")) is not None:
            s.report.remark("the script names a project file: what that held before the script is not read")
        if isinstance(given.get("design", given.get("designname")), str):
            s.design.name = given.get("design", given.get("designname"))
        return s.app

    def get(self, s, name):
        if name in ("modeler", "vars"):
            return self.modeler
        if name == "variable_manager":
            return self.vars
        if name == "materials":
            return _Materials()
        if name == "setups":
            return self.setups
        if name.lower() in ("axis", "plane", "axisdir"):
            return Module(f"ansys.{name}")
        if name in ASIDE:
            if ASIDE[name]:
                s.report.left_out(s.line, ASIDE[name])
            return Unknown(f"{name} belongs to the running program", idle=True)
        if name == "design_name":
            return s.design.name
        if name in IDLE:
            return Call(lambda s, a, k: Unknown(f"{name}() belongs to the running program", idle=True))
        do = getattr(self, "do_" + SAME.get(name, name), None)
        return Call(do) if do else Unknown(f"{name} is not known")

    def set(self, s, name, v):
        if name == "solution_type":
            if str(v).lower().replace(" ", "") not in SOLUTIONS:
                raise ScriptError(f"a solution of the type {v}")
            s.design.solution = SOLUTIONS[str(v).lower().replace(" ", "")]
        elif name not in ("autosave", "enable_desktop_logs"):
            super().set(s, name, v)

    def item(self, s, key):
        return self.vars.item(s, key)

    def put(self, s, key, v):
        self.vars.put(s, key, v)

    def do_change_material_override(self, s, a, k):
        s.design.metal_wins = s.bind(a, k, "material_override?")["material_override"] is not False

    def do_value_with_units(self, s, a, k):
        v = s.bind(a, k, "value unit?")
        return v["value"] if isinstance(v["value"], str) else f"{v['value']!r}{v['unit'] or s.design.unit}"

    # -- solutions

    def do_create_setup(self, s, a, k):
        name = k.pop("name", k.pop("setupname", None)) or (a[0] if a else None)
        name = name or f"Setup{len(self.setups) + 1}"
        k.pop("setup_type", None)
        new = _Setup(name)
        for key, v in k.items():
            new.props.put(s, key, v)
        self.setups.append(new)
        return new

    def _setup(self, s, name):
        found = [x for x in self.setups if name in (x, x.name)]
        if not found:
            raise ScriptError(f"there is no setup {name!r}")
        return found[0]

    def do_create_linear_count_sweep(self, s, a, k):
        v = s.bind(a, k, "setup unit start_frequency stop_frequency num_of_freq_points? name? save_fields? "
                   "save_rad_fields? sweep_type? interpolation_tol? interpolation_max_solutions?")
        return self._setup(s, v["setup"]).swept(v["start_frequency"], v["stop_frequency"], v["unit"],
                                                v["num_of_freq_points"], None, v["name"])

    def do_create_linear_step_sweep(self, s, a, k):
        v = s.bind(a, k, "setup unit start_frequency stop_frequency step_size name? save_fields? "
                   "save_rad_fields? sweep_type?")
        return self._setup(s, v["setup"]).swept(v["start_frequency"], v["stop_frequency"], v["unit"], None,
                                                v["step_size"], v["name"])

    # -- conditions

    def _condition(self, s, kind, v, **args) -> None:
        names = [c.name for c in s.design.conditions]
        name = v.get("name") or next(n for i in range(1, len(names) + 2)
                                     if (n := f"{kind.split()[0]} {i}") not in names)
        if v.get("is_infinite_ground"):
            raise ScriptError("an infinite ground plane")
        s.design.conditions.append(Condition(kind, str(name), s.places(v["assignment"]), args, s.line))

    def do_perfect_e(self, s, a, k):
        self._condition(s, "perfect e", s.bind(a, k, "assignment name? is_infinite_ground?"))

    def do_perfect_h(self, s, a, k):
        self._condition(s, "perfect h", s.bind(a, k, "assignment name?"))

    def do_radiation(self, s, a, k):
        self._condition(s, "radiation", s.bind(a, k, "assignment name?"))

    def do_finite_conductivity(self, s, a, k):
        v = s.bind(a, k, "assignment material? use_thickness? thickness? roughness? is_infinite_ground? "
                   "is_two_side? is_internal? is_shell_element? use_huray? radius? ratio? name? "
                   "conductivity?")
        if v["use_huray"] or v["roughness"] and not re.match(r"\s*0*\.?0*\s*[a-z]*\s*$", str(v["roughness"])):
            raise ScriptError("a rough surface")
        if v["material"] is None and v["conductivity"] is None:
            raise ScriptError("neither a material nor a conductivity")
        self._condition(s, "finite conductivity", v, material=v["material"],
                        **({"conductivity": v["conductivity"]} if v["conductivity"] is not None else {}),
                        thickness=v["thickness"] if v["use_thickness"] else None)

    def do_impedance(self, s, a, k):
        v = s.bind(a, k, "assignment name? resistance? reactance? is_infinite_ground?")
        self._condition(s, "impedance", v, resistance=50 if v["resistance"] is None else v["resistance"],
                        reactance=v["reactance"] or 0)

    @staticmethod
    def _line(v):
        """A direction or the two ends of a line, or None where the script does not say it."""
        if v is None:
            return None
        if isinstance(v, (list, tuple)):
            return [_point(p) for p in _point(v, 2)]
        return _axis(v)

    def do_rlc(self, s, a, k):
        v = s.bind(a, k, "assignment start_direction? name? rlc_type? resistance? inductance? capacitance?")
        kind = str(v["rlc_type"] or "Parallel").lower()
        if kind not in ("parallel", "serial", "series"):
            raise ScriptError(f"elements connected as {kind}")
        self._condition(s, "rlc", v, line=self._line(v["start_direction"]), parallel=kind == "parallel",
                        **{n: v[n] for n in ("resistance", "inductance", "capacitance") if v[n] is not None})

    def _port(self, s, v):
        for n in ("create_port_sheet", "create_pec_cap", "is_microstrip"):
            if v.get(n):
                raise ScriptError(f"a port with {n}: its faces are drawn by PyAEDT")
        if isinstance(v["deembed"], (int, float)) and v["deembed"]:
            raise ScriptError("a port whose plane is moved (deembed)")
        return {"impedance": 50 if v["impedance"] is None else v["impedance"]}

    def do_lumped_port(self, s, a, k):
        v = s.bind(a, k, "assignment reference? create_port_sheet? port_on_plane? integration_line? "
                   "impedance? name? renormalize? deembed? terminals_rename?")
        self._condition(s, "lumped port", v, **self._port(s, v), line=self._line(v["integration_line"]))

    def do_wave_port(self, s, a, k):
        v = s.bind(a, k, "assignment reference? create_port_sheet? create_pec_cap? integration_line? "
                   "port_on_plane? modes? impedance? name? renormalize? deembed? is_microstrip? vfactor? "
                   "hfactor? terminals_rename? characteristic_impedance?")
        self._condition(s, "wave port", v, **self._port(s, v), modes=v["modes"] or 1,
                        renormalize=v["renormalize"] is not False)

    # -- open space

    def do_create_open_region(self, s, a, k):
        v = s.bind(a, k, "frequency? boundary? apply_infinite_ground? gp_axis?")
        if v["apply_infinite_ground"]:
            raise ScriptError("an infinite ground plane")
        try:
            freq = Names(attached=True)(_near(v["frequency"] or "1GHz"))
            hertz = freq.to("Hz") if any(freq.dim) else 1e9 * freq.to("1")
        except ExpressionError as e:
            raise ScriptError(str(e)) from None
        pad = f"{299792458.0 / hertz / 4!r}m"
        body = s.drawn("region", "Region", "vacuum", pads=[pad] * 6, percent=False)
        s.design.conditions.append(Condition("radiation", "open region", [Place(body.name)], {}, s.line))
        s.report.changed(s.line, "a box of empty space a quarter of a wavelength beyond the drawing, with "
                         "OpenEM's absorber behind it")
        return True


def _near(text):
    return re.sub(r"(?<=[\d.])\s+(?=[A-Za-z])", "", text) if isinstance(text, str) else text


#: The names of a call in other versions.
SAME = {"assign_perfecte_to_sheets": "perfect_e", "assign_perfect_e": "perfect_e",
        "assign_perfecth_to_sheets": "perfect_h", "assign_perfect_h": "perfect_h",
        "assign_radiation_boundary_to_objects": "radiation",
        "assign_radiation_boundary_to_faces": "radiation",
        "assign_finite_conductivity": "finite_conductivity", "assign_coating": "finite_conductivity",
        "assign_impedance_to_sheet": "impedance", "assign_lumped_rlc_to_sheet": "rlc"}


class _Variables(Thing):
    """The design variables."""

    def item(self, s, key):
        return _Variable(key) if key in s.design.variables else Unknown(f"there is no variable {key!r}")

    def put(self, s, key, v):
        if u := _wild(v):
            raise ScriptError(f"the value of {key} is not known: {u.why}")
        if isinstance(v, _Variable):
            v = v.key
        if not isinstance(key, str) or not isinstance(v, (str, int, float)):
            raise ScriptError("a variable that is no number and no text")
        s.design.variables[key] = v

    def get(self, s, name):
        if name in ("set_variable", "add_variable"):
            def put(s, a, k):
                v = s.bind(a, k, "name expression read_only? hidden? description? overwrite?")
                self.put(s, v["name"], v["expression"])
            return Call(put)
        return super().get(s, name)


class _Variable(Thing):
    def __init__(self, key):
        self.key = key

    def get(self, s, name):
        if name == "name":
            return self.key
        if name in ("expression", "string_value"):
            return s.design.variables[self.key]
        if name not in ("evaluated_value", "numeric_value"):
            return super().get(s, name)
        names = Names({n: _near(v) for n, v in s.design.variables.items()}, attached=True)
        try:
            v = names.value(self.key)
            if name == "evaluated_value":
                return float(v.number.real) if not any(v.dim) else f"{v.to('m')!r}m"
            if not any(v.dim):
                return float(v.number.real)
            units, todo = set(), [self.key]
            for n in todo:                                   # all that it is made of
                text = str(s.design.variables[n])
                units |= set(re.findall(r"(?<![A-Za-z_$])\d+\.?\d*(?:e[-+]?\d+)?\s*([a-zA-Z]+)", text))
                todo += [m for m in re.findall(r"[A-Za-z_$][\w$]*", text)
                         if m in s.design.variables and m not in todo]
            if len(units) != 1:
                return Unknown(f"the unit in which {self.key} would be given")
            return v.to(units.pop())
        except ExpressionError as e:
            return Unknown(str(e))


class _Materials(Thing):
    def get(self, s, name):
        if name == "add_material":
            def add(s, a, k):
                new = s.bind(a, k, "name properties?")
                if new["properties"]:
                    raise ScriptError("the properties of a material in one call")
                s.design.materials[new["name"]] = {}
                return _Material(new["name"])
            return Call(add)
        return super().get(s, name)

    def item(self, s, key):
        if key not in s.design.materials:
            return Unknown(f"the material {key!r} is not in the script")
        return _Material(key)


class _Material(Thing):
    WORDS = {"permittivity": "permittivity", "dielectric_loss_tangent": "loss_tangent",
             "conductivity": "conductivity", "permeability": "permeability"}
    OTHER = ("thermal_conductivity", "mass_density", "specific_heat", "youngs_modulus", "poissons_ratio",
             "thermal_expansion_coefficient")

    def __init__(self, name):
        self.name = name

    def get(self, s, name):
        return self.name if name == "name" else super().get(s, name)

    def set(self, s, name, v):
        if u := _wild(v):
            raise ScriptError(f"{name} is not known: {u.why}")
        if name in self.OTHER:
            s.report.left_out(s.line, "it has no effect on a wave")
            return
        if name not in self.WORDS:
            raise ScriptError(f"{name} of a material")
        s.design.materials[self.name][self.WORDS[name]] = v


class _Props(Thing):
    """The settings of a setup or a sweep."""

    def __init__(self, known: tuple):
        self.known, self.values = known, {}

    def item(self, s, key):
        return self.values.get(key, Unknown(f"the setting {key} was not made in the script"))

    def put(self, s, key, v):
        if key in self.known:
            if u := _wild(v):
                raise ScriptError(f"{key} is not known: {u.why}")
            self.values[key] = v
        else:
            s.report.left_out(f"setting {key}", "it says how HFSS refines and solves")

    def get(self, s, name):
        return Call(lambda s, a, k: None) if name in ("update", "analyze") else super().get(s, name)


class _Setup(Thing):
    def __init__(self, name):
        self.name, self.sweeps = name, []
        self.props = _Props(("Frequency", "MinimumFrequency", "NumModes", "MultipleAdaptiveFreqsSetup"))

    def get(self, s, name):
        if name in ("name", "props"):
            return getattr(self, name)
        if name in IDLE:
            return Call(lambda s, a, k: None)
        do = getattr(self, "do_" + name, None)
        return Call(do) if do else super().get(s, name)

    def item(self, s, key):
        return self.props.item(s, key)

    def put(self, s, key, v):
        self.props.put(s, key, v)

    def swept(self, first, last, unit, count, step, name=None) -> _Sweep:
        new = _Sweep(name or f"Sweep{len(self.sweeps) + 1}")
        new.ends = [v if v is None or isinstance(v, str) else f"{v!r}{unit or 'GHz'}"
                    for v in (first, last, step)]
        new.count = count
        self.sweeps.append(new)
        return new

    def do_create_frequency_sweep(self, s, a, k):
        v = s.bind(a, k, "unit? start_frequency? stop_frequency? num_of_freq_points? name? sweep_type?")
        if v["start_frequency"] is None or v["stop_frequency"] is None:
            raise ScriptError("a sweep without its ends")
        return self.swept(v["start_frequency"], v["stop_frequency"], v["unit"], v["num_of_freq_points"], None,
                          v["name"])

    def do_add_sweep(self, s, a, k):
        given = dict(zip(("name", "sweep_type"), a), **{RENAMED.get(n, n): v for n, v in k.items()})
        new = self.swept(None, None, None, None, None, given.pop("name", None))
        given.pop("sweep_type", None)
        for key, v in given.items():
            new.props.put(s, key, v)
        return new

    def record(self, s) -> Setup:
        sweeps = []
        for w in self.sweeps:
            p = w.props.values
            first, last, step = (p.get(k, v) for k, v in zip(("RangeStart", "RangeEnd", "RangeStep"), w.ends))
            kind = p.get("RangeType", "LinearCount" if w.count or "RangeCount" in p else "")
            if kind == "SinglePoints":
                last, step = first, None
            if first is None or last is None:
                s.report.refused(f"sweep {w.name} of setup {self.name}", "the script does not say its ends")
                continue
            count = p.get("RangeCount", w.count) if kind != "LinearStep" else None
            sweeps.append((first, last, count, step if count is None else None))
        p = self.props.values
        freq = p.get("MinimumFrequency" if s.design.solution == "eigenmode" else "Frequency")
        return Setup(str(self.name), freq, p.get("NumModes"), sweeps)


class _Sweep(Thing):
    def __init__(self, name):
        self.name, self.ends, self.count = name, [None] * 3, None
        self.props = _Props(("RangeStart", "RangeEnd", "RangeStep", "RangeCount", "RangeType"))

    def get(self, s, name):
        if name in ("name", "props"):
            return getattr(self, name)
        return Call(lambda s, a, k: None) if name in IDLE else super().get(s, name)


class _Body(Thing):
    """A body of the drawing."""
    LOOKS = ("color", "transparency", "display_wireframe", "group_name", "history")

    def __init__(self, name, points=None):
        self.name, self.points = name, points

    def get(self, s, name):
        if name == "name" or name == "id":
            return self.name if name == "name" else self
        if name == "material_name":
            return s.design.made_of[self.name]
        if name == "points" and self.points is not None:
            return self.points
        if m := re.fullmatch(r"(top|bottom)_face_([xyz])", name):
            return _Face(Place(self.name, side=m.group(2) + ("+" if m.group(1) == "top" else "-")))
        if name in _Modeler.CHANGES:
            return Call(lambda s, a, k: s.app.modeler.change(s, name, [self, *a], k))
        return super().get(s, name)

    def set(self, s, name, v):
        if u := _wild(v):
            raise ScriptError(f"{name} is not known: {u.why}")
        if name == "material_name":
            s.design.made_of[self.name] = v
        elif name == "name":
            self._rename(s, s.new(v, "body"))
        elif name == "solve_inside":
            s.report.left_out(s.line, "OpenEM has fields inside everything but metals")
        elif name not in self.LOOKS:
            super().set(s, name, v)

    def _rename(self, s, new: str) -> None:
        old, d = self.name, s.design
        d.made_of = {new if n == old else n: m for n, m in d.made_of.items()}
        for step in d.steps:
            step.body = new if step.body == old else step.body
            for key in ("others", "of"):
                v = step.args.get(key)
                if v is not None:
                    step.args[key] = [new if n == old else n for n in v] if key == "others" else (
                        new if v == old else v)
        for c in d.conditions:
            c.places = [Place(new, p.at, p.side) if p.body == old else p for p in c.places]
        self.name = new


class _Face(Thing):
    def __init__(self, place: Place):
        self.place = place


class _Component(Thing):
    """A layout within the drawing."""


class _Modeler(Thing):
    """``hfss.modeler``: what draws."""
    CHANGES = ("move", "rotate", "mirror", "unite", "subtract", "intersect", "duplicate_along_line",
               "duplicate_around_axis", "duplicate_and_mirror", "sweep_along_vector", "thicken_sheet")

    def get(self, s, name):
        if name == "model_units":
            return s.design.unit
        if name == "object_names":
            return list(s.design.made_of)
        if name in self.CHANGES:
            return Call(lambda s, a, k: self.change(s, name, a, k))
        if name in IDLE:
            return Call(lambda s, a, k: None)
        do = getattr(self, "do_" + name, None)
        return Call(do) if do else Unknown(f"modeler.{name} is not known")

    def set(self, s, name, v):
        if name != "model_units":
            super().set(s, name, v)
        elif _wild(v) or not isinstance(v, str):
            raise ScriptError("a unit that is not known")
        elif v != s.design.unit and any(_plain(x.args) for x in s.design.steps):
            raise ScriptError("the unit changes after something was drawn in numbers without one")
        else:
            s.design.unit = v

    def item(self, s, key):
        return _Body(s.names_of(key)[0])

    def do_get_object_from_name(self, s, a, k):
        return _Body(s.names_of(s.bind(a, k, "assignment")["assignment"])[0])

    def do_get_faceid_from_position(self, s, a, k):
        v = s.bind(a, k, "origin assignment? unit?")
        if v["assignment"] is None or v["unit"] not in (None, s.design.unit):
            raise ScriptError("the face at a point without the name of its body")
        return _Face(Place(s.names_of(v["assignment"])[0], at=tuple(_point(v["origin"]))))

    def do_insert_layout_component(self, s, a, k):
        if len(a) + len(k) != 1 or (k and "name" not in k and "input_file" not in k):
            raise ScriptError("a layout that is moved, turned or changed as it is put in")
        if len(s.layouts) != 1:
            raise ScriptError("one of several layouts" if s.layouts else
                              "a layout that the script does not draw")
        s.layouts[0].draw(s)
        return _Component()

    # -- bodies and sheets

    def do_create_box(self, s, a, k):
        v = s.bind(a, k, "origin sizes name? material?")
        return s.drawn("box", v["name"], v["material"], origin=_point(v["origin"]), size=_point(v["sizes"]))

    def do_create_cylinder(self, s, a, k):
        v = s.bind(a, k, "orientation origin radius height num_sides? name? material?")
        if v["num_sides"]:
            raise ScriptError("a cylinder with a number of sides")
        return s.drawn("cylinder", v["name"], v["material"], origin=_point(v["origin"]),
                       axis=_axis(v["orientation"]), radius=v["radius"], height=v["height"])

    def do_create_cone(self, s, a, k):
        v = s.bind(a, k, "orientation origin bottom_radius top_radius height name? material?")
        return s.drawn("cone", v["name"], v["material"], origin=_point(v["origin"]),
                       axis=_axis(v["orientation"]), bottom=v["bottom_radius"], top=v["top_radius"],
                       height=v["height"])

    def do_create_sphere(self, s, a, k):
        v = s.bind(a, k, "origin radius name? material?")
        return s.drawn("sphere", v["name"], v["material"], origin=_point(v["origin"]), radius=v["radius"])

    def do_create_torus(self, s, a, k):
        v = s.bind(a, k, "origin major_radius minor_radius axis? name? material?")
        return s.drawn("torus", v["name"], v["material"], origin=_point(v["origin"]),
                       axis=_axis(v["axis"] or "Z"), major=v["major_radius"], minor=v["minor_radius"])

    def _covered(self, v):
        if v["is_covered"] is False:
            raise ScriptError("an outline without a face in it")

    def do_create_rectangle(self, s, a, k):
        v = s.bind(a, k, "orientation origin sizes name? material? is_covered?")
        self._covered(v)
        return s.drawn("rectangle", v["name"], v["material"], origin=_point(v["origin"]),
                       axis=_axis(v["orientation"]), size=_point(v["sizes"], 2))

    def do_create_circle(self, s, a, k):
        v = s.bind(a, k, "orientation origin radius num_sides? is_covered? name? material?")
        self._covered(v)
        if v["num_sides"]:
            raise ScriptError("a circle with a number of sides")
        return s.drawn("circle", v["name"], v["material"], origin=_point(v["origin"]),
                       axis=_axis(v["orientation"]), radius=v["radius"])

    def do_create_polyline(self, s, a, k):
        v = s.bind(a, k, "points segment_type? cover_surface? close_surface? name? material? xsection_type? "
                   "xsection_orient? xsection_width? xsection_topwidth? xsection_height? xsection_num_seg? "
                   "xsection_bend_type?")
        if v["segment_type"] not in (None, "Line") or not isinstance(v["points"], (list, tuple)):
            raise ScriptError("a line with other parts than straight ones")
        points = [_point(p) for p in v["points"]]
        closed = bool(v["close_surface"]) or len(points) > 3 and points[0] == points[-1]
        kind = v["xsection_type"]
        if kind in (None, "None"):
            if v["cover_surface"] and not closed:
                raise ScriptError("the face in a line that is open")
            body = s.drawn("polygon" if v["cover_surface"] else "line", v["name"], v["material"],
                           points=points[:-1] if points[0] == points[-1] else points)
        elif kind != "Rectangle" or closed or v["xsection_bend_type"] not in (None, "Corner"):
            raise ScriptError(f"a {'closed ' if closed else ''}line with a cross-section of the type {kind}")
        else:
            way = v["xsection_orient"]
            body = s.drawn("strip", v["name"], v["material"], points=points,
                           width=1 if v["xsection_width"] is None else v["xsection_width"],
                           height=1 if v["xsection_height"] is None else v["xsection_height"],
                           across=None if way in (None, "Auto") else _axis(way))
        body.points = points
        return body

    def do_create_spiral(self, s, a, k):
        """A strip around the origin whose first sides touch a circle of ``internal_radius``. Every side is
        longer than the one before by the same length, such that a turn ends ``width + spacing`` further out.
        The last turn lacks half a turn, and the strip ends on the x axis."""
        v = s.bind(a, k, "internal_radius? width? spacing? turns? faces? thickness? material? name?")
        r, w, gap, turns, faces, thick = (
            fallback if v[n] is None else v[n] for n, fallback in (
                ("internal_radius", 10), ("width", 2), ("spacing", 1), ("turns", 5), ("faces", 8),
                ("thickness", 0)))
        if not all(isinstance(x, (int, float)) for x in (r, w, gap, turns, faces, thick)):
            raise ScriptError("a spiral whose sizes are not numbers")
        if thick <= 0 or r <= 0 or faces < 3 or faces != int(faces) or not 1 <= turns * faces < 10_000:
            raise ScriptError("a spiral without a thickness, or with sizes that make none")
        angle, turn = math.pi / 2, 2 * math.pi / faces
        side = 2 * r * math.tan(turn / 2)
        more = (w + gap) / sum(n * math.cos(angle + n * turn) for n in range(1, int(faces) + 1))
        points = [[r, 0, 0], [r, side / 2, 0]]
        for _ in range(int(turns * faces) - int(faces) // 2 - 1):
            side, angle = side + more, angle + turn
            points.append([points[-1][0] + side * math.cos(angle), points[-1][1] + side * math.sin(angle), 0])
        points.append([points[-1][0], 0, 0])
        body = s.drawn("strip", v["name"], v["material"] or "copper", points=points, width=w, height=thick,
                       across=None)
        body.points = points
        return body

    def do_create_region(self, s, a, k):
        v = s.bind(a, k, "pad_value? pad_type? name? pad_percent? is_percentage?")
        percent = v["is_percentage"] is not False
        if v["pad_type"] is not None:
            percent = str(v["pad_type"]).startswith("Percentage")
            if not percent and v["pad_type"] != "Absolute Offset":
                raise ScriptError(f"a region by {v['pad_type']}")
        pads = v["pad_value"] if v["pad_percent"] is None else v["pad_percent"]
        pads = 300 if pads is None else pads
        if isinstance(pads, (list, tuple)):
            if len(set(pads)) != 1 or len(pads) != 6:
                raise ScriptError("a region with other distances at its ends: use create_air_region, which "
                                  "names them")
            pads = pads[0]
        return s.drawn("region", v["name"] or "Region", None, pads=[pads] * 6, percent=percent)

    def do_create_air_region(self, s, a, k):
        v = s.bind(a, k, "x_pos? y_pos? z_pos? x_neg? y_neg? z_neg? is_percentage?")
        return s.drawn("region", "Region", None, percent=v["is_percentage"] is not False,
                       pads=[v[f"{c}_{e}"] or 0 for c in "xyz" for e in ("pos", "neg")])

    # -- changes

    def change(self, s, name, a, k):
        return getattr(self, "to_" + name)(s, a, k)

    def to_move(self, s, a, k):
        v = s.bind(a, k, "assignment vector")
        for n in s.names_of(v["assignment"]):
            s.step("move", n, by=_point(v["vector"]))
        return True

    def to_rotate(self, s, a, k):
        v = s.bind(a, k, "assignment axis angle? unit?")
        angle = 90 if v["angle"] is None else v["angle"]
        for n in s.names_of(v["assignment"]):
            s.step("turn", n, axis=_axis(v["axis"]),
                   angle=angle if isinstance(angle, str) else f"{angle!r}{v['unit'] or 'deg'}")
        return True

    def _copies(self, s, assignment, count, change) -> list:
        """Names of the copies 1 to ``count`` of bodies; ``change(name, n)`` puts the n-th in its place."""
        out = []
        for old in s.names_of(assignment):
            for n in range(1, count + 1):
                new = s.new(old, "body")
                s.design.made_of[new] = s.design.made_of[old]
                s.step("copy", new, of=old)
                change(new, n)
                out.append(new)
        return out

    def _clones(self, v) -> int:
        n = 2 if v["clones"] is None else v["clones"]
        if not isinstance(n, int) or not 2 <= n <= 1000 or v.get("attach"):
            raise ScriptError("copies in a number that is not known, or copies that stay one body")
        return n - 1                                         # the first one counts

    def to_mirror(self, s, a, k):
        v = s.bind(a, k, "assignment origin vector duplicate? is_3d_comp? geometry_only?")
        args = {"at": _point(v["origin"]), "normal": _point(v["vector"])}
        if v["duplicate"]:
            return self._copies(s, v["assignment"], 1, lambda name, n: s.step("mirror", name, **args))
        for n in s.names_of(v["assignment"]):
            s.step("mirror", n, **args)
        return True

    def to_duplicate_and_mirror(self, s, a, k):
        return self.to_mirror(s, a, {**k, "duplicate": True})

    def to_duplicate_along_line(self, s, a, k):
        v = s.bind(a, k, "assignment vector clones? attach?")
        by = _point(v["vector"])

        def set_down(name, n):
            for _ in range(n):
                s.step("move", name, by=by)
        return self._copies(s, v["assignment"], self._clones(v), set_down)

    def to_duplicate_around_axis(self, s, a, k):
        v = s.bind(a, k, "assignment axis angle? clones? create_new_objects?")
        angle, axis = 90 if v["angle"] is None else v["angle"], _axis(v["axis"])

        def set_down(name, n):
            for _ in range(n):
                s.step("turn", name, axis=axis, angle=angle if isinstance(angle, str) else f"{angle!r}deg")
        return self._copies(s, v["assignment"], self._clones(v), set_down)

    def _combine(self, s, kind, names, others, keep):
        for n in names:
            s.step(kind, n, others=others, keep=keep)
        if not keep:
            for n in others:
                s.design.made_of.pop(n, None)

    def to_unite(self, s, a, k):
        v = s.bind(a, k, "assignment others? purge? keep_originals?")
        names = s.names_of([*_rows(v["assignment"]), *_rows(v["others"])])
        self._combine(s, "unite", names[:1], names[1:], bool(v["keep_originals"]))
        return names[0]

    def to_intersect(self, s, a, k):
        v = s.bind(a, k, "assignment others? keep_originals?")
        names = s.names_of([*_rows(v["assignment"]), *_rows(v["others"])])
        self._combine(s, "intersect", names[:1], names[1:], bool(v["keep_originals"]))
        return names[0]

    def to_subtract(self, s, a, k):
        v = s.bind(a, k, "blank_list tool_list keep_originals?")
        blanks, tools = s.names_of(v["blank_list"]), s.names_of(v["tool_list"])
        keep = v["keep_originals"] is not False              # PyAEDT keeps the tools unless it is told not to
        for n in blanks[:-1]:
            s.step("subtract", n, others=tools, keep=True)
        self._combine(s, "subtract", blanks[-1:], tools, keep)
        return True

    def to_sweep_along_vector(self, s, a, k):
        v = s.bind(a, k, "assignment vector draft_angle? draft_type?")
        if v["draft_angle"]:
            raise ScriptError("a sweep with slanted sides")
        for n in s.names_of(v["assignment"]):
            s.step("extrude", n, by=_point(v["vector"]))
        return True

    def to_thicken_sheet(self, s, a, k):
        v = s.bind(a, k, "assignment thickness both_sides?")
        for n in s.names_of(v["assignment"]):
            s.step("thicken", n, by=v["thickness"], both=bool(v["both_sides"]))
        return _Body(s.names_of(v["assignment"])[0])


def _plain(v) -> bool:
    """Whether there is a length without a unit in the settings of a step."""
    if isinstance(v, dict):
        return not v.get("percent") and any(_plain(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return any(map(_plain, v))
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0


def _rows(v) -> list:
    return [] if v is None else list(v) if isinstance(v, (list, tuple)) else [v]
