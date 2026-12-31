# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Lock the module boundary: neither the solver nor the way from a description to its results may
import tidy3d, not even transitively.

Why this test has to exist: a GPU job container may not be able to install tidy3d (the preinstalled
packages conflict with its dependencies), so the solving path has to stay clean. It went wrong once
in practice: ``serialize.py`` imported a dataclass from ``scene.py``, ``scene.py`` had
``import tidy3d`` at the top level, so ``import openem.serialize`` dragged tidy3d in and the job
died with ``ModuleNotFoundError``.

The same holds for everything a description goes through (:mod:`openem.spec`, the page and the
chat): it is made of the objects of :mod:`openem.em`, and Tidy3D is only needed to run a script
that was written for it. ``nb/`` holds what such a script goes through (web.run, gradients); the old
paths ``openem.autograd_hook`` and ``openem.shapegrad`` are forwarding shims (tests/test_nb_shim.py).

Run in a subprocess, because in this process tidy3d was long since imported by another test, which
makes checking sys.modules meaningless.
"""

import json
import os
import pathlib
import subprocess
import sys

ROOT = str(pathlib.Path(__file__).resolve().parents[1])

#: The modules a job container uses; not one of them may touch tidy3d
SOLVER_CHAIN = ["openem.model", "openem.grid", "openem.cpml", "openem.waveform",
                "openem.serialize", "openem.solver", "openem.flux",
                "openem.shutoff", "openem.device"]


def test_solver_chain_is_tidy3d_free():
    """This runs on machines without cupy too: it checks tidy3d, which has nothing to do with
    having a GPU.

    Import them one at a time and skip whichever stops at ``import cupy``: ``openem.solver`` needs
    cupy at the top level, so on a CPU-only machine (public CI included) it cannot be imported at
    all. On CPU this therefore covers what each module does before it reaches cupy, and only a
    machine with cupy gets full coverage. But when the boundary is broken it is almost always an
    extra ``import tidy3d`` at some module's top level, and either kind of machine catches that on
    the spot.
    """
    code = (
        "import importlib, sys\n"
        f"for name in {SOLVER_CHAIN!r}:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except ModuleNotFoundError as e:\n"
        "        if e.name != 'cupy':\n"
        "            raise\n"
        "leaked = sorted(m for m in sys.modules if m.split('.')[0] == 'tidy3d')\n"
        "assert not leaked, 'these modules dragged tidy3d in: ' + repr(leaked)\n"
        "print('OK')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"stdout={r.stdout}\nstderr={r.stderr}"


#: What a description goes through, from its text to its results: the page and the chat run on this
DESCRIPTION_CHAIN = ["openem.em", "openem.scene", "openem.spec", "openem.rf", "openem.farfield",
                     "openem.antennas", "openem.nb.backend", "openem.ui.studio",
                     "openem.ui.server", "openem.ui.assistant"]


def test_the_description_chain_does_not_import_tidy3d():
    """Importing it does not load Tidy3D, installed or not."""
    code = (
        "import importlib, sys\n"
        f"for name in {DESCRIPTION_CHAIN!r}:\n"
        "    importlib.import_module(name)\n"
        "leaked = sorted(m for m in sys.modules if m.split('.')[0] == 'tidy3d')\n"
        "assert not leaked, leaked[:3]\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"stdout={r.stdout}\nstderr={r.stderr}"


#: A patch antenna on a board, coarse and small so that the numpy solver is done in seconds
DESCRIPTION = {
    "unit": "mm", "frequency": {"min": 8, "max": 12, "unit": "GHz", "points": 5},
    "materials": {"board": {"permittivity": 2.2, "loss_tangent": 0.01}},
    "objects": [
        {"name": "substrate", "shape": "box", "center": [0, 0, 0.8], "size": [16, 16, 1.6],
         "material": "board"},
        {"name": "ground", "shape": "box", "center": [0, 0, 0], "size": [16, 16, 0],
         "material": "pec"},
        {"name": "patch", "shape": "box", "center": [0, 0, 1.6], "size": [9, 9, 0],
         "material": "pec"}],
    "ports": [{"name": "feed", "center": [0, -2, 0.8], "size": [1, 0, 1.6], "voltage_axis": "z",
               "impedance": 50}],
    "monitors": [
        {"name": "sheet", "type": "field", "center": [0, 0, 2.4], "size": [16, 16, 0]},
        {"name": "up", "type": "flux", "center": [0, 0, 4.0], "size": [20, 20, 0]},
        {"name": "pattern", "type": "far_field"}],
    "mesh": {"cells_per_wavelength": 8},
}


def test_a_description_runs_without_tidy3d(tmp_path):
    """From a description to its results on the numpy solver, with every import of Tidy3D made to
    fail, as on a machine that does not have it."""
    code = (
        "import json, sys\n"
        "sys.modules['tidy3d'] = None\n"
        "from openem.ui import studio\n"
        "description, folder = json.loads(sys.argv[1]), sys.argv[2]\n"
        "studio.preview(description)\n"
        "studio.run(description, folder)\n"
        "saved = json.load(open(folder + '/monitors.json'))\n"
        "assert sorted({e['monitor'] for e in saved}) == ['pattern', 'sheet', 'up'], saved\n"
    )
    r = subprocess.run([sys.executable, "-c", code, json.dumps(DESCRIPTION), str(tmp_path)],
                       capture_output=True, text=True, cwd=tmp_path,
                       env={**os.environ, "OPENEM_ENGINE": "cpu", "PYTHONPATH": ROOT})
    assert r.returncode == 0, f"stdout={r.stdout[-2000:]}\nstderr={r.stderr[-3000:]}"
