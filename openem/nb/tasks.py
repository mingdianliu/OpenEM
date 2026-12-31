# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""``web.upload``, ``web.start``, ``web.monitor``, ``web.load`` and their kin, on this machine.

Besides ``web.run``, a notebook can take a simulation through these steps one by one. Once
OpenEM is installed as the solver, a simulation that is uploaded stays here: ``upload`` gives it
an id of this session, ``load`` and ``download`` solve it, once, and the steps in between have
nothing to do. An id that ``upload`` did not give is refused: OpenEM does not fetch results.
"""

from __future__ import annotations

import itertools
import types

_COUNT = itertools.count(1)
_TASKS: dict = {}                       # id -> [simulation, name, its data once it is solved]


def _task(task_id) -> list:
    if task_id not in _TASKS:
        raise ValueError(f"{task_id!r} was not uploaded in this session. OpenEM solves on this machine and "
                         "fetches nothing: hand the simulation to web.run, or upload it again.")
    return _TASKS[task_id]


def upload(simulation, task_name: str | None = None, *_a, verbose: bool = True, **_k) -> str:
    """Keep ``simulation`` for :func:`load` and return the id it has in this session."""
    task_id = f"openem-local-{next(_COUNT)}"
    _TASKS[task_id] = [simulation, task_name or "openem", None]
    if verbose:
        print(f"[openem] {task_name or 'simulation'}: kept on this machine as {task_id}, solved when it is loaded")
    return task_id


def start(task_id, *_a, **_k) -> None:
    """Nothing to start: :func:`load` solves."""
    _task(task_id)


def load(task_id, path=None, *_a, verbose: bool = True, **_k):
    """The data of an uploaded simulation, also written to ``path`` when one is given."""
    from openem.nb import backend

    task = _task(task_id)
    if task[2] is None:
        task[2] = backend.openem_run(task[0], task_name=task[1], path=path, verbose=verbose)
    elif path:
        task[2].to_file(str(path))
    return task[2]


def download(task_id, path="simulation_data.hdf5", *_a, verbose: bool = True, **_k) -> None:
    """The file that :func:`load` writes."""
    load(task_id, path=path, verbose=verbose)


def get_info(task_id, *_a, **_k):
    """What there is to say about an uploaded simulation."""
    _, name, data = _task(task_id)
    return types.SimpleNamespace(taskId=task_id, taskName=name, realFlexUnit=0.0, estFlexUnit=0.0,
                                 status="success" if data is not None else "draft")


def delete(task_id, *_a, **_k):
    """Forget an uploaded simulation."""
    info = get_info(task_id)
    del _TASKS[task_id]
    return info


def install() -> None:
    """Put these in the place of Tidy3D's functions of the same names."""
    import tidy3d.web as web
    from tidy3d.web.api import webapi

    here = dict(upload=upload, start=start, monitor=start, load=load, download=download,
                get_info=get_info, delete=delete, abort=delete)
    for module in (web, webapi):
        for name, function in here.items():
            if hasattr(module, name):
                setattr(module, name, function)
