# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The tasks without the chat interface: the model writes a Python script.

    python -m evaluation.script --out results --label my-model --repeats 3
    python -m evaluation.script --inspect script.py       # what a script builds

The model gets the goal and all facts of a task in one message (the "detailed" request of
:mod:`evaluation.episode`) and :data:`GUIDE`, which writes out the Python interface of OpenEM the
way ``openem.spec.GUIDE`` writes out the description format. It answers with one script that
defines ``build()``. The script is checked (:func:`check`) and executed in a process of its own
(:func:`apart`), and the simulation it builds is run. Whatever fails on the way, in the script
or in the run, goes back to the model as it is, at most :data:`REPAIRS` times. The first run
that finishes is measured with the checks of the task, the same ones as in
:mod:`evaluation.episode`; nothing about its results goes back.

The records go to ``<out>/episodes_script.jsonl`` in the form :mod:`evaluation.summarize` reads:
the request is "detailed" and the aid that was taken away is "interface". The reference values
come from ``<out>/reference.json``, which ``python -m evaluation.run --out <out> --reference``
makes.

A script of a language model is code from outside. It is treated as the work of an author who
means well and may still do the wrong thing: start a run in the cloud, save a file, draw a
figure. :func:`check` refuses a script that imports anything but the modules of :data:`MODULES`
or names a way to files, to other programs or to the network. A script that passes is executed
in a process that has no network, cannot write into files and is stopped after
:data:`BUILD_SECONDS`; what it built comes back as data, and the process that runs the
simulation never executes the script. This keeps accidents out. It is not a sandbox: do not
hand it the script of an author who wants out.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import concurrent.futures
import importlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np

from evaluation import measure as ms
from evaluation import tasks as tk
from evaluation.episode import Recorder, _checks

#: How often a script may be corrected after an error.
REPAIRS = 3
#: The largest grid that is run, as ``mesh.max_cells`` of a description.
MAX_CELLS = 50_000_000
#: The most cell updates a run may ask for (cells times time steps).
MAX_UPDATES = 2e13
#: Seconds a script may take to build its simulation.
BUILD_SECONDS = 180.0

GUIDE = """\
The script is one Python module that defines build(). build() returns a dict; it runs nothing
itself. The script may import only math, numpy, tidy3d and, from openem, the modules rf, mesh,
antennas and scene.meshing (and typing, dataclasses, itertools and functools). It cannot read
or write files, plot, or start a run (tidy3d.web is refused). In a Tidy3D simulation every
length is in micrometres (1 mm is 1000), every frequency in Hz and every time in seconds.

    import numpy as np
    import tidy3d as td
    from openem import mesh, rf
    from openem.scene import meshing

    def build():
        ...
        return {"simulation": sim, "ports": ports, "drive": ["1"], "frequencies": freqs}

simulation   a td.Simulation(center=, size=, structures=, medium=, boundary_spec=, monitors=,
             run_time=, shutoff=, grid_spec=, subpixel=). With ports it holds no sources.
domain       center and size of the td.Simulation. A quarter of a wavelength (at the middle of
             the band) of air between the structures and every open side is the usual choice.
             A conducting wall sits on the structures themselves: with a ground plane at z = 0,
             the box begins at z = 0.
structures   a list; where two overlap, the later one wins, also on a face they share. So
             a metal sheet on the surface of a dielectric is listed after the dielectric. And
             where a dielectric is cut into a block of metal (a cavity) or lies on one, each
             flat face the two share gets a td.PEC sheet, listed after the dielectric; an
             object that passes through such a face (a probe) is listed after the sheet.
             td.Structure(geometry=td.Box(center=(x, y, z), size=(sx, sy, sz)),
                          medium=td.Medium(permittivity=4.4), name="substrate")
             Other shapes: td.Cylinder(center=, radius=, length=, axis=2), td.Sphere(center=,
             radius=), td.PolySlab(vertices=[(u, v), ...], axis=2, slab_bounds=(low, high)).
             td.Medium takes a relative permittivity and optionally a conductivity in S/um
             (S/m times 1e-6). A perfect conductor is medium=td.PEC. A td.Box of td.PEC may
             have size 0 along one axis: a sheet, the usual way to write a ground plane, a
             patch or a strip. The medium around the structures is air unless medium= is given.
boundaries   td.BoundarySpec(x=td.Boundary.pml(), y=td.Boundary.pml(),
                             z=td.Boundary(minus=td.PECBoundary(), plus=td.PML()))
             per side td.PML() (open space), td.PECBoundary() (electric wall),
             td.PMCBoundary() (magnetic wall); td.Boundary.periodic() for a periodic axis. The
             absorber of an open side is added outside the box of the simulation.
ports        lumped ports: a voltage source with a series resistance between two conductors.
             rf.LumpedPort(name="feed", center=(x, y, z), size=(sx, sy, sz), voltage_axis=2,
                           impedance=50.0)
             voltage_axis is 0, 1 or 2 for x, y or z. The size along it is the gap between the
             two conductors and the port has to span it exactly, for example from the ground
             plane to the strip above it. The other two sizes may be 0 (a wire) or the width of
             the strip. Ports are not part of the td.Simulation: return them under "ports".
drive        the names of the ports to excite, one run each. Default: the first port.
frequencies  the frequencies of the S-parameters, in Hz, for example
             np.linspace(2e9, 12e9, 201). The pulse of the ports covers this band.
sources      instead of ports, for scattering and optics, inside the td.Simulation:
             td.PlaneWave(center=(x, y, z0), size=(td.inf, td.inf, 0), direction="+",
                          pol_angle=0.0, source_time=rf.default_source_time(freqs))
             td.PointDipole(center=(x, y, z), polarization="Ez", source_time=...)
             pol_angle 0 puts the electric field along the first of the two axes across the
             direction of travel. rf.default_source_time(freqs) is a pulse that covers freqs.
monitors     inside the td.Simulation:
             td.FluxMonitor(center=(x, y, z), size=(sx, sy, 0), freqs=list(freqs), name="through")
             td.FieldMonitor(center=, size=, freqs=[f1, f2], name="cut")
far_field    a key of the returned dict: up to 8 frequencies of the band, in Hz, at which the
             radiation into open space is wanted: directivity, gain, radiation efficiency,
             beamwidths and pattern cuts. Nothing is placed for it in the script: the field is
             recorded on a box around all structures. There has to be air between the
             structures and the absorber on every open side; a td.PECBoundary() wall acts as
             an unbounded ground plane.
grid         OpenEM places the grid. Give the td.Simulation any grid_spec
             (td.GridSpec.uniform(dl=...) with a tenth of its largest size will do) and then
             call
             sim = meshing.auto_grid(sim, cells_per_wavelength=20, freq_max=freqs.max(),
                                     min_cells={"substrate": [0, 0, 3]}, extra_regions=[...])
             min_cells asks for a least number of cells across a named structure along x, y
             and z (0 asks for nothing). Layers that are thin against the wavelength need it:
             three cells or more across a substrate, and more under a narrow strip: the cells
             between a strip and its ground plane should be no thicker than a sixth of the
             strip width. At the free edge of a td.PEC sheet the grid line sits a third of a
             cell inside the sheet, which lets the sheet act with its true size;
             edge_correction=False puts a line on the edge. A gap between two td.PEC sheets of
             one plane (two coupled lines, a slot) gets cells of its own that keep its two
             edges where they are drawn; gap_cells=n asks for a number of cells across it
             instead (2 or more; 0 leaves the gap to the other rules).
             A port needs grid lines on its faces: pass one region per port in extra_regions,
             mesh.Region(low_corner, high_corner, cells=(2, 0, 1), name="port feed"), with the
             two corners of the port, 1 cell asked along its voltage axis, 2 along a width
             that is not 0 and 0 along a size that is 0.
run          run_time is the longest the run may take, in seconds of simulated time;
             max(200 / f_mid, 30 / f_min) suits a band from f_min to f_max around f_mid.
             shutoff=1e-6 ends the run earlier, once the energy of the field has decayed to
             that fraction of its peak. subpixel=td.SubpixelSpec(pec=td.Staircasing()) keeps
             the time step as large as the grid allows.
design       antennas.microstrip_width(impedance, permittivity, thickness) and
             antennas.effective_permittivity(permittivity, width, thickness) are the closed
             forms of a microstrip line, in metres. antennas.patch_antenna(frequency,
             permittivity, thickness, loss_tangent, impedance)["design"] designs a probe-fed
             rectangular patch, from Hz and metres to millimetres: "width", "length" (the
             resonant length), "feed_offset" (the distance of the feed from a radiating edge,
             on the centre line, at which the input resistance is the impedance) and "board"
             (the sides of a board and ground sheet that suit the patch, along its width and
             along its length).
limits       a grid of at most 50 million cells, and cells times time steps at most 2e13.
"""

SYSTEM = (
    "You write simulation scripts for OpenEM, an open-source FDTD solver that runs Tidy3D "
    "simulations and adds lumped ports to them. The user describes a device and what they want "
    "to see. Answer with one Python script in one ```python block, written by the rules below. "
    "The script is executed to build the simulation, and the simulation is then run. When "
    "either fails you get the error and send a corrected script. You cannot ask the user "
    "anything: choose sensible values for whatever was not given.\n\n" + GUIDE)
NO_CODE = ("Your answer holds no ```python block with a function build(). Send the whole "
           "script in one ```python block.")
NOT_BUILT = ("The script did not build a simulation:\n\n{error}\n\nSend the corrected script, "
             "complete, in one ```python block.")
NOT_RUN = ("The simulation was built, but its run failed:\n\n{error}\n\nSend the corrected "
           "script, complete, in one ```python block.")

# ---------------------------------------------------------------------------------------------
# Checking a script before it is executed
# ---------------------------------------------------------------------------------------------

#: The modules a script may import.
MODULES = ("math", "numpy", "tidy3d", "openem.rf", "openem.mesh", "openem.antennas",
           "openem.scene.meshing", "__future__", "typing", "dataclasses", "itertools",
           "functools")
#: ``from <package> import <names>`` that stand for modules of :data:`MODULES`.
_PACKAGES = {"openem": {"rf", "mesh", "antennas"}, "openem.scene": {"meshing"}}
#: Names a script may not use at all.
NAMES = frozenset(
    "open exec eval compile getattr setattr delattr globals locals vars input breakpoint exit "
    "quit help".split())
#: Attributes a script may not touch: running, saving, loading, drawing, and the modules that
#: lead to files, to other programs or to the network.
ATTRIBUTES = frozenset(
    "web plugins run run_async solve solve_together attach collect collect_together "
    "save savez savez_compressed savetxt load loadtxt genfromtxt fromfile tofile memmap "
    "fromregex DataSource to_file from_file to_hdf5 from_hdf5 to_hdf5_gz from_hdf5_gz to_json "
    "from_json to_yaml from_yaml to_gds to_gds_file to_gdstk to_gdspy from_gds to_stl dump "
    "open write write_text write_bytes read_text read_bytes unlink remove rmdir rmtree mkdir "
    "makedirs rename touch chmod show savefig system popen Popen spawn fork kill check_output "
    "check_call environ getenv ctypeslib f2py distutils lib testing test os sys subprocess "
    "shutil pathlib importlib builtins socket ctypes pickle tempfile urllib requests http io "
    "gzip h5py json glob ui nb cli spec backend studio".split())
_BUILTINS = (
    "abs all any bool complex dict divmod enumerate filter float frozenset int isinstance iter "
    "len list map max min next pow print range repr reversed round set slice sorted str sum "
    "tuple zip ArithmeticError AssertionError Exception IndexError KeyError RuntimeError "
    "TypeError ValueError ZeroDivisionError __build_class__ __import__").split()


class ScriptError(ValueError):
    """What is wrong with a script, in words that go back to its author."""


def check(code: str) -> list:
    """What a script holds that is not allowed; an empty list when it may be executed."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"line {exc.lineno or 0}: SyntaxError: {exc.msg}"]
    found = set()

    def refuse(node, text):
        found.add((node.lineno, text))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in MODULES:
                    refuse(node, f"import {alias.name} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            module, names = node.module or "", {alias.name for alias in node.names}
            if node.level or not (module in MODULES or names <= _PACKAGES.get(module, set())):
                refuse(node, f"from {'.' * node.level}{module} import "
                             f"{', '.join(sorted(names))} is not allowed")
            for name in sorted(names):
                if name in ATTRIBUTES or name.startswith("_") or name == "*":
                    refuse(node, f"importing {name} is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith(("_", "plot")) or node.attr in ATTRIBUTES:
                refuse(node, f".{node.attr} is not allowed")
        elif isinstance(node, ast.Name) and node.id != "__name__" and (
                node.id in NAMES or node.id.startswith("__")):
            refuse(node, f"{node.id} is not allowed")
    return [f"line {line}: {text}" for line, text in sorted(found)]


def _simulation(text: str):
    """The ``td.Simulation`` of its JSON text."""
    import tidy3d as td

    read = getattr(td.Simulation, "model_validate_json", None) or td.Simulation.parse_raw
    return read(text)


def _told(exc: BaseException, code: str) -> str:
    """An error of a script the way its author would see it: its kind, its message, and the
    line of the script it came from."""
    text = f"{type(exc).__name__}: {exc}"
    lines = [frame.lineno for frame in traceback.extract_tb(exc.__traceback__)
             if frame.filename == "script.py"]
    rows = code.splitlines()
    if lines and 0 < lines[-1] <= len(rows):
        text += f"\n(line {lines[-1]} of the script: {rows[lines[-1] - 1].strip()})"
    return text[:2500]


def _load(code: str) -> dict:
    """Execute a script and return what its ``build()`` gives as plain data: ``simulation``
    (the JSON text of the ``td.Simulation``), ``ports`` (dicts), ``drive`` (names),
    ``frequencies`` and ``far_field`` (Hz).

    Only for a process that may be lost (:func:`apart` starts one).

    Raises:
        ScriptError: the script is not allowed, fails, or returns something else.
    """
    import tidy3d as td

    from openem import rf

    problems = check(code)
    if problems:
        raise ScriptError("The script was not executed. " + "; ".join(problems[:12]))
    # The import statements were checked above. The import function itself has to be the real
    # one: numpy and others import parts of themselves from compiled code while a script runs.
    scope = {"__builtins__": {name: getattr(builtins, name) for name in _BUILTINS},
             "__name__": "script"}
    try:
        exec(compile(code, "script.py", "exec"), scope)  # noqa: S102  (checked above)
        if not callable(scope.get("build")):
            raise ScriptError("The script defines no function build().")
        parts = scope["build"]()
    except ScriptError:
        raise
    except Exception as exc:  # whatever the script raises goes back to its author
        raise ScriptError(_told(exc, code)) from None

    keys = ("simulation", "ports", "drive", "frequencies", "far_field")
    if not isinstance(parts, dict) or not set(parts) <= set(keys):
        raise ScriptError(f"build() has to return a dict with keys of {', '.join(keys)}.")
    sim = parts.get("simulation")
    if not isinstance(sim, td.Simulation):
        raise ScriptError('build() has to return a td.Simulation under "simulation".')
    ports = list(parts.get("ports") or [])
    names = [getattr(p, "name", None) for p in ports]
    if not all(isinstance(p, rf.LumpedPort) for p in ports) or len(set(names)) != len(names):
        raise ScriptError('"ports" has to be a list of rf.LumpedPort with different names.')
    try:
        given = parts.get("frequencies")
        freqs = np.sort(np.asarray([] if given is None else given, dtype=np.float64).ravel())
        far = parts.get("far_field")
        far = np.sort(np.asarray([] if far is None else far, dtype=np.float64).ravel())
    except (TypeError, ValueError):
        raise ScriptError('"frequencies" and "far_field" have to be numbers in Hz.') from None
    if freqs.size and not (np.all(np.isfinite(freqs)) and freqs[0] > 0):
        raise ScriptError('"frequencies" have to be positive numbers in Hz.')
    if ports and freqs.size < 2:
        raise ScriptError('With ports, "frequencies" has to hold the frequencies of the '
                          "S-parameters, two or more.")
    drive = parts.get("drive") or names[:1]
    drive = [drive] if isinstance(drive, str) else list(drive)
    if not set(drive) <= set(names) or len(set(drive)) != len(drive):
        raise ScriptError(f'"drive" names {drive}, and the ports are {names}.')
    if far.size and not (far.size <= 8 and np.all(np.isfinite(far)) and far[0] > 0):
        raise ScriptError('"far_field" takes up to 8 frequencies, positive numbers in Hz.')
    if far.size and ports and not (far[0] >= freqs[0] * (1 - 1e-9)
                                   and far[-1] <= freqs[-1] * (1 + 1e-9)):
        raise ScriptError('With ports, "far_field" takes frequencies inside the band of '
                          '"frequencies".')
    text = sim.json()
    try:
        same = _simulation(text) == sim
    except Exception:  # what cannot be read back cannot be handed on
        same = False
    if not same:
        raise ScriptError("The simulation cannot be handed on as plain data. A script cannot "
                          "use media, sources or monitors that hold arrays of their own.")
    return {"simulation": text, "ports": [p.as_dict() for p in ports], "drive": drive,
            "frequencies": freqs.tolist(), "far_field": far.tolist()}


#: The boundaries of Tidy3D in the words of a description.
_KINDS = {"PML": "pml", "StablePML": "pml", "Absorber": "pml", "PECBoundary": "pec",
          "PMCBoundary": "pmc", "Periodic": "periodic", "BlochBoundary": "periodic"}


def built(parts: dict):
    """What the solver takes, an :class:`openem.spec.Built`, from the parts of a script (the
    ``"parts"`` of :func:`apart`). The faces of the far-field box are added to the simulation,
    as for the ``far_field`` monitor of a description, and the flux monitors are listed for
    saving.

    Raises:
        ScriptError: nothing excites the simulation, a port does not fit the grid, the far
            field cannot be taken, or the run would be larger than :data:`MAX_CELLS` and
            :data:`MAX_UPDATES` allow.
    """
    import tidy3d as td

    from openem import ports as ports_core
    from openem import rf
    from openem import spec as sp
    from openem.scene import boundaries

    sim = _simulation(parts["simulation"])
    ports = [rf.LumpedPort.from_dict(p) for p in parts["ports"]]
    freqs = np.asarray(parts["frequencies"], dtype=np.float64)
    d_lo, d_hi = (np.asarray(corner, dtype=np.float64) for corner in sim.bounds)
    if ports and sim.sources:
        raise ScriptError("The simulation holds sources and there are ports as well. With ports "
                          "the td.Simulation has to be without sources: the ports excite it.")
    if not ports and not sim.sources:
        raise ScriptError('Nothing excites the simulation: return ports under "ports", or give '
                          "the td.Simulation a source.")
    cells, steps = int(np.prod(sim.grid.num_cells)), int(sim.num_time_steps)
    if cells > MAX_CELLS:
        raise ScriptError(f"The grid has {cells:,} cells "
                          f"({' x '.join(str(n) for n in sim.grid.num_cells)}); at most "
                          f"{MAX_CELLS:,} are run.")
    if cells * steps > MAX_UPDATES:
        raise ScriptError(f"The run would take {cells:,} cells times {steps:,} time steps, "
                          f"{cells * steps:.2g} cell updates; at most {MAX_UPDATES:.0e} are run.")
    if ports:
        tol = 1e-9 * float(np.max(d_hi - d_lo))
        for p in ports:
            half = np.divide(p.size, 2)
            if np.any(np.subtract(p.center, half) < d_lo - tol) or np.any(
                    np.add(p.center, half) > d_hi + tol):
                raise ScriptError(f"port {p.name!r} reaches outside the box of the simulation, "
                                  f"{d_lo.tolist()} to {d_hi.tolist()} um")
        grid = boundaries.build_grid(sim)
        try:
            for p in ports:
                ports_core.locate(grid, p)
            rf.attach(sim, ports, drive=parts["drive"][0],
                      source_time=rf.default_source_time(freqs))
        except Exception as exc:  # the words of the solver go back to the author
            raise ScriptError(f"{type(exc).__name__}: {exc}"[:2500]) from None
    records = []
    if parts["far_field"]:
        boxes = [s.geometry.bounds for s in sim.structures]
        boxes += [(np.subtract(p.center, np.divide(p.size, 2)),
                   np.add(p.center, np.divide(p.size, 2))) for p in ports]
        boxes += [(np.asarray(q.center, dtype=float), np.asarray(q.center, dtype=float))
                  for q in sim.sources if isinstance(q, td.PointDipole)]
        lo = np.maximum(np.min([b[0] for b in boxes], axis=0), d_lo)
        hi = np.minimum(np.max([b[1] for b in boxes], axis=0), d_hi)
        kinds = {a: [_KINDS.get(kind, "pml") for kind in pair]
                 for a, pair in zip("xyz", boundaries.boundary_types(sim))}
        try:
            record, faces = sp.far_field_box("far_field", np.asarray(parts["far_field"]),
                                             {"boundaries": kinds}, lo, hi, d_lo, d_hi, 1.0,
                                             lib=td)
        except sp.SpecError as exc:
            raise ScriptError(str(exc)) from None
        sim = sim.updated_copy(monitors=list(sim.monitors) + faces)
        records.append(record)
    flux = [{"name": m.name, "type": "flux"} for m in sim.monitors
            if isinstance(m, td.FluxMonitor)]
    return sp.Built(spec={"monitors": flux}, sim=sim, ports=ports, drive=list(parts["drive"]),
                    freqs=freqs, scale=1.0, far_fields=records)


def _confine() -> None:
    """Take the network and the writing into files away from this process."""
    import socket

    class NoSocket(socket.socket):
        def __init__(self, *args, **kwargs):
            raise OSError("a script has no network")

    def refuse(*args, **kwargs):
        raise OSError("a script has no network")

    socket.socket, socket.create_connection, socket.getaddrinfo = NoSocket, refuse, refuse
    try:
        import resource
        import signal
    except ImportError:                              # not on this platform
        return
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)    # a write then fails with an error
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))


def _child(path: str) -> None:
    """What the process of :func:`apart` does: build the simulation of the script in a file
    and print it, with what was found, as one line of JSON."""
    import tidy3d                    # everything is imported before the process is confined

    from openem import antennas, mesh, rf, spec  # noqa: F401
    from openem.scene import boundaries, meshing  # noqa: F401

    # the scripts are written with Tidy3D's classes, and the pulse they ask for goes into them
    made = rf.default_source_time
    rf.default_source_time = lambda freqs, lib=tidy3d: made(freqs, lib)
    code = pathlib.Path(path).read_text()
    _confine()
    try:
        parts = _load(code)
        b = built(parts)
        out = {"ok": True, "cells": int(np.prod(b.sim.grid.num_cells)),
               "grid": [int(n) for n in b.sim.grid.num_cells],
               "time_steps": int(b.sim.num_time_steps), "parts": parts}
    except ScriptError as exc:
        out = {"ok": False, "error": str(exc)}
    print("PARTS|" + json.dumps(out), flush=True)


def apart(code: str, timeout: float = BUILD_SECONDS) -> dict:
    """Build the simulation of a script in a process of its own, which has no network and
    cannot write into files, and which may never end or bring its interpreter down without
    doing either to the caller.

    Returns:
        ``{"ok": True, "cells", "grid", "time_steps", "parts"}``, with the parts for
        :func:`built` and :func:`solve`, or ``{"ok": False, "error"}``.
    """
    problems = check(code)
    if problems:                                     # nothing to start a process for
        return {"ok": False, "error": "The script was not executed. " + "; ".join(problems[:12])}
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("TIDY3D", "SIMCLOUD"))}
    root = str(pathlib.Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    env.update(CUDA_VISIBLE_DEVICES="", OPENEM_ENGINE="cpu")     # it builds; it solves nothing
    with tempfile.TemporaryDirectory(prefix="openem-script-") as tmp:
        path, work = pathlib.Path(tmp, "script.py"), pathlib.Path(tmp, "empty")
        path.write_text(code)
        work.mkdir()
        try:
            proc = subprocess.run([sys.executable, "-m", "evaluation.script", "--child", str(path)],
                                  capture_output=True, text=True, timeout=timeout, cwd=work,
                                  env=env, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"Building the simulation took more than {timeout:g} s "
                                          "and was stopped."}
    answers = [ln for ln in proc.stdout.splitlines() if ln.startswith("PARTS|")]
    if not answers:
        last = [ln for ln in proc.stderr.splitlines() if ln.strip()][-1:]
        return {"ok": False, "error": "The script ended the interpreter"
                                      + (f": {last[0][:300]}" if last else ".")}
    return json.loads(answers[-1].split("|", 1)[1])


def solve(parts: dict, folder, progress=lambda phase, step=None, steps=None: None) -> dict:
    """Run the simulation a script built (the ``"parts"`` of :func:`apart`) on this machine and
    write the results into ``folder`` the way :func:`openem.ui.studio.run` writes those of a
    description.

    Returns:
        ``{"cells", "time_steps", "seconds"}``.
    """
    from openem.ui import studio

    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return studio.run_built(built(parts), folder, progress)


# ---------------------------------------------------------------------------------------------
# One episode
# ---------------------------------------------------------------------------------------------

_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def code_of(reply: str) -> str | None:
    """The script of a reply: the content of its last fenced block that defines ``build``."""
    blocks = [b for b in _BLOCK.findall(reply or "") if "def build" in b]
    return blocks[-1] if blocks else None


def episode(task: dict, recorder: Recorder, reference: dict, folder, runner=solve,
            inspector=apart, repairs: int = REPAIRS) -> dict:
    """One task: a script, its corrections while it fails, and the checks of the first run
    that finishes.

    Args:
        recorder: The model, as :class:`evaluation.episode.Recorder` wraps it.
        reference: The values of the reference run of the task, by check name.
        folder: Where the runs write their results, one folder per attempt.
        runner: ``runner(parts, folder) -> {"cells", "time_steps", "seconds"}``; :func:`solve`
            on this machine by default. A ``TimeoutError`` of it means that no machine took
            the run, which ends the episode without a result.
        inspector: ``inspector(code) -> {"ok", ...}``; :func:`apart` by default.
    """
    record = {"task": task["id"], "family": task["family"], "style": "detailed",
              "started": time.time()}
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{task['goal']} {task['facts']}"}]
    folder = pathlib.Path(folder)
    attempts, code, info, where = [], None, None, None
    try:
        recorder.phase = "setup"
        for n in range(repairs + 1):
            reply = recorder(messages, []).get("content") or ""
            code = code_of(reply)
            if code is None:
                step = {"stage": "answer", "error": NO_CODE}
            else:
                seen = inspector(code)
                if not seen["ok"]:
                    step = {"stage": "check" if check(code) else "build", "error": seen["error"]}
                else:
                    step = {"stage": "run", "cells": seen["cells"],
                            "time_steps": seen["time_steps"]}
                    recorder.phase = "run"
                    try:
                        info, where = runner(seen["parts"], folder / f"attempt-{n}"), n
                    except TimeoutError:
                        raise
                    except Exception as exc:  # a run that fails is told to the author
                        step["error"] = f"{type(exc).__name__}: {exc}"[:1500]
                    recorder.phase = "setup"
            attempts.append(step)
            if "error" not in step:
                break
            text = step["error"] if step["stage"] == "answer" else (
                NOT_RUN if step["stage"] == "run" else NOT_BUILT).format(error=step["error"])
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": text}]
        stages = [a["stage"] for a in attempts]
        record["setup"] = {"valid": "run" in stages, "first_attempt_valid": stages[0] == "run",
                           "asked_first": False, "attempts": len(attempts), "stages": stages,
                           "errors": [a.get("error") for a in attempts],
                           **recorder.summary()}
        record["script"] = code
        if info is None:
            if "run" in stages:
                record["run"] = {"state": "error", "error": attempts[-1].get("error")}
            return record
        record["setup"]["cells"] = attempts[-1]["cells"]
        record["run"] = {"state": "done", "at_once": len(attempts) == 1, **info}
        record["checks"] = _checks(ms.Run(folder / f"attempt-{where}"), task, reference)
        record["success"] = all(c["ok"] for c in record["checks"])
    except Exception as exc:  # the model or the machine that solves could not be reached
        what = f"{type(exc).__name__}: {exc}"
        outside = isinstance(exc, TimeoutError) or any(
            mark in what for mark in ("language model", "the command", "Codex tool"))
        record["error"] = {"phase": recorder.phase, "what": what, "outside": outside,
                           "trace": traceback.format_exc(limit=4)}
    finally:
        record["seconds"] = round(time.time() - record.pop("started"), 1)
        record["totals"] = recorder.summary()
        record["calls"] = recorder.calls
    return record


def _function(name: str | None, default):
    if not name:
        return default
    module, _, function = name.partition(":")
    return getattr(importlib.import_module(module), function)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inspect", metavar="FILE", help="say what the script in a file builds; "
                    "nothing is run")
    ap.add_argument("--child", metavar="FILE", help=argparse.SUPPRESS)
    ap.add_argument("--out", help="folder for the records and the working files")
    ap.add_argument("--label", help="name of the model in the records")
    ap.add_argument("--tasks", help="comma-separated task ids; by default all")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--repairs", type=int, default=REPAIRS)
    ap.add_argument("--workers", type=int, default=2, help="episodes at the same time")
    ap.add_argument("--runner", help="module:function that runs what a script built, in place "
                    "of solve")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds for one model answer")
    args = ap.parse_args(argv)
    if args.child:
        return _child(args.child)
    if args.inspect:
        seen = apart(pathlib.Path(args.inspect).read_text())
        seen.pop("parts", None)
        print(json.dumps(seen, indent=1))
        return None
    if not (args.out and args.label):
        raise SystemExit("--out and --label are required")

    from openem.ui import assistant

    out = pathlib.Path(args.out)
    path = out / "reference.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing; python -m evaluation.run --out {out} --reference "
                         "makes it")
    ref = json.loads(path.read_text())
    wanted = args.tasks.split(",") if args.tasks else None
    unknown = set(wanted or []) - set(tk.BY_ID)
    if unknown:
        raise SystemExit(f"unknown task {sorted(unknown)}; there are {sorted(tk.BY_ID)}")
    runner = _function(args.runner, solve)
    log = out / "episodes_script.jsonl"
    done = set()
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if not (r.get("error") or {}).get("outside"):
                done.add((r["label"], r["task"], r["repeat"]))
    jobs = [(t, rep) for rep in range(args.repeats) for t in tk.TASKS
            if (wanted is None or t["id"] in wanted) and (args.label, t["id"], rep) not in done]
    lock = threading.Lock()

    def one(job):
        task, rep = job
        name = f"{task['id']}-script-{rep}-{int(time.time())}"
        recorder = Recorder(lambda m, t: assistant.complete(m, t, timeout=args.timeout))
        record = episode(task, recorder, ref[task["id"]]["values"],
                         out / "work" / (args.label + "+script") / name, runner,
                         repairs=args.repairs)
        record.update(label=args.label, repeat=rep, ablations=["interface"], work=name)
        with lock:
            with log.open("a") as fh:
                fh.write(json.dumps(record) + "\n")
        setup = record.get("setup") or {}
        brief = {"task": task["id"], "repeat": rep, "success": record.get("success"),
                 "stages": setup.get("stages"), "run": (record.get("run") or {}).get("state"),
                 "failed": [c["name"] for c in record.get("checks", []) if not c["ok"]],
                 "seconds": record["seconds"], "error": (record.get("error") or {}).get("what")}
        print(f"EPISODE|{args.label}+script|{json.dumps(brief)}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, jobs))
    return None


if __name__ == "__main__":
    main()
