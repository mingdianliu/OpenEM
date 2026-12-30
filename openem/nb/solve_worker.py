# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Solve a scene on the local GPU and store every monitor output as ``ours.npz``.

In-process: ``solve_dir(work, out, scene=sc)``. It also runs as a subprocess on a stored scene
(``scene.npz``), ``python -m openem.nb.solve_worker <work> <out>``. Set ``OPENEM_SUBPROCESS=1`` when
a long notebook does dozens of solves and you want device memory isolated between them; the
integration layer then stores the scene and takes the subprocess route on its own.

``OPENEM_ENGINE=cpu`` runs the scene on the numpy solver (:mod:`openem.cpu_solver`) instead, for a
machine without a GPU. The GPU modules are imported only when the GPU solver is the one that runs,
so this module, and with it the whole run path, loads without cupy.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

from openem import knobs, serialize

#: Called as ``on_progress(step, n_total)`` while the numpy solver runs (every few hundred steps),
#: when set. The local interface shows it; a CPU run takes minutes.
on_progress = None


def run_scene(sc, steps: int | None = None):
    """Run a scene on the solver ``OPENEM_ENGINE`` names and return its ``Result``."""
    engine = knobs.env("ENGINE")
    if engine == "cpu":
        from openem import cpu_solver
        return cpu_solver.run(sc, num_steps=steps, use_shutoff=steps is None, verbose=True,
                              progress=on_progress)
    if engine != "gpu":
        raise ValueError(f"OPENEM_ENGINE={engine!r}: expected gpu or cpu")
    from openem import solver
    from openem.device import Kernels
    return solver.run(sc, num_steps=steps, use_shutoff=steps is None, kernels=Kernels(), verbose=True)


def save_result(res, path: pathlib.Path, extra: dict | None = None, about: dict | None = None) -> float:
    """``solver.Result`` to an npz.

    Keys: ``mon:<name>`` phasors, ``monf:<name>`` frequencies, and ``fld:``, ``tim:``, ``ftm:`` for
    the field and time-domain data. ``about`` is added to the summary of the run in ``__meta``.
    """
    arrs = dict(extra or {})
    for n, p in res.phasors.items():
        arrs[f"mon:{n}"] = p.data
        arrs[f"monf:{n}"] = np.asarray(p.freqs)
    for attr, tag in (("field_phasors", "fld"), ("time_samples", "tim"), ("flux_time", "ftm")):
        for n, a in (getattr(res, attr, {}) or {}).items():
            arrs[f"{tag}:{n}"] = a
    from openem.results import result_meta
    meta = {**result_meta(res), **(about or {})}
    total = sum(a.nbytes for a in arrs.values())
    if total > float(os.environ.get("OPENEM_OUT_MAX_GB", "20")) * 1e9:
        path.with_suffix(".TOOBIG").write_text(json.dumps(meta))
        return -total / 1e6
    np.savez(path, __meta=json.dumps(meta), **arrs)
    return total / 1e6


def solve_dir(work: pathlib.Path, out: pathlib.Path, steps: int | None = None, subprocess_: bool = False,
              scene=None) -> pathlib.Path:
    """Solve ``scene``, or ``work/scene.npz`` when none is given, write ``out/ours.npz``, and return
    that path. A subprocess reads the file."""
    work, out = pathlib.Path(work), pathlib.Path(out)
    if subprocess_:
        cmd = [sys.executable, "-u", "-m", "openem.nb.solve_worker", str(work), str(out)]
        if steps is not None:
            cmd += ["--steps", str(steps)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=float(os.environ.get("OPENEM_SOLVE_TIMEOUT", "86400")))
        if r.returncode != 0 or not (out / "ours.npz").exists():
            raise RuntimeError(f"subprocess solve failed:\n{(r.stdout or '')[-1500:]}\n{(r.stderr or '')[-800:]}")
        return out / "ours.npz"
    out.mkdir(parents=True, exist_ok=True)
    about = {"began": time.time()}
    sc = serialize.load(work / "scene.npz") if scene is None else scene
    about.update(shape=[int(n) for n in sc.shape], num_time_steps=int(sc.num_time_steps))
    res = run_scene(sc, steps)
    extra = {}
    plan_f = work / "td_coords.npz"          # optional: pre-generated readout coordinates in Tidy3D convention
    if plan_f.exists() and res.field_phasors:
        from openem import td_readout
        extra = td_readout.finalize(sc, res.field_phasors, dict(np.load(plan_f)))
    mb = save_result(res, out / "ours.npz", extra=extra, about=about)
    print(f"SOLVE|{work.name}|{res.steps_run}|{int(res.shutoff_triggered)}|{res.stop_reason or '-'}|"
          f"{int(np.prod(sc.shape))}|{res.wall_seconds:.1f}|{mb:.1f}", flush=True)
    return out / "ours.npz"


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work"); ap.add_argument("out"); ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    solve_dir(a.work, a.out, steps=a.steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
