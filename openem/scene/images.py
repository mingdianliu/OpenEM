# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The mirror images of sources that lie beside a plane of symmetry.

``symmetry`` says that the fields on one side of a plane are the mirror image of those on the other,
so a source on one side has an image on the other: a solver that keeps half of the domain has it
without a word. OpenEM runs the whole domain, where the image has to be put in. Point dipoles and
uniform currents bring theirs along (``scene.sources.mirror_images``); this is for guided modes,
beams and tabulated currents and fields. The case that matters most is a run backwards for the
amplitude at one of two mirrored outputs: without the image, its field is that of an objective at
one output in a device that is free to become asymmetric.

A source whose middle is on the plane is symmetric by itself and is not touched.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from openem.grid import MIRROR_SIGN, YEE_ON_EDGE, cyclic_axes
from openem.scene.kinds import is_a
from openem.units import UM

#: A source may reach this many cells beyond a plane and still count as one beside it: the currents
#: of a run backwards lie on the samples of a monitor, which begin outside it.
REACH = 3
KINDS = ("ModeSource", "GaussianBeam", "AstigmaticGaussianBeam", "ThinLensBeam", "CustomCurrentSource",
         "CustomFieldSource", "PointDipole", "UniformCurrentSource")


def beside(sim, source, grid=None) -> list[int]:
    """The axes with a plane of symmetry on one side of which ``source`` lies.

    Raises:
        NotImplementedError: a source that crosses a plane without being symmetric about it.
    """
    out = []
    if not (any(int(s) for s in sim.symmetry) and is_a(source, *KINDS)):
        return out
    for d in range(3):
        if not int(sim.symmetry[d]) or not float(sim.size[d]):
            continue
        plane, half = float(sim.center[d]), float(sim.size[d]) / 2
        low, high = (min(max(float(b[d]) - plane, -half), half) for b in source.bounds)
        if abs(low + high) <= 1e-6 * half:
            continue
        edges = np.asarray(sim.grid.boundaries.to_list[d] if grid is None else grid.axes[d].edges / UM, float)
        middle = edges.size // 2
        slack = float(edges[min(middle + REACH, edges.size - 1)] - edges[middle])
        if low < -slack and high > slack:
            raise NotImplementedError(
                f"a {type(source).__name__} that crosses the plane of symmetry across {'xyz'[d]} without "
                "being symmetric about it: put its middle on the plane, or all of it on one side")
        out.append(d)
    return out


def with_images(sim, source, grid, made: list) -> list:
    """``made``, the records of the scene for ``source``, with those of its images."""
    for d in beside(sim, source, grid):
        cells = grid.axes[d].n
        made = [one for record in made for one in _joined(record, d, int(sim.symmetry[d]), cells)]
    return made


def _joined(record, d: int, symmetry: int, cells: int) -> list:
    """A source of the scene and its image across the middle of axis ``d``, which has ``cells``."""
    if hasattr(record, "indices"):                       # currents at places of the grid
        name = ("H" if record.magnetic else "E") + "xyz"[record.component]
        there = np.array(record.indices)
        there[:, d] = _across(there[:, d], name, d, cells)
        inside = there[:, d] < cells
        coef = symmetry * MIRROR_SIGN[name][d] * record.coef[inside]
        return [replace(record, indices=np.concatenate([record.indices, there[inside]]),
                        coef=np.concatenate([record.coef, coef]))]
    t1, t2 = cyclic_axes(record.axis)
    images = {}
    for field, name in (("ey", "E" + "xyz"[t1]), ("ez", "E" + "xyz"[t2]),
                        ("hy", "H" + "xyz"[t1]), ("hz", "H" + "xyz"[t2])):
        for key in (f"{field}_inc", f"bb_{field}"):
            profile = getattr(record, key)
            if profile is None:
                continue
            image = symmetry * MIRROR_SIGN[name][d] * profile
            if d == record.axis:         # H is kept as that of a wave upwards, and this one turns round
                image = image if name[0] == "E" else -image
            else:
                at = (t1, t2).index(d) - 2
                image = np.take(image, _across(np.arange(cells), name, d, cells) % cells, axis=at) + profile
            images[key] = np.ascontiguousarray(image)
    if d != record.axis:
        return [replace(record, **images)]
    return [record, replace(record, plane_index=cells - record.plane_index, direction=-record.direction,
                            **images)]


def _across(index: np.ndarray, name: str, d: int, cells: int) -> np.ndarray:
    """The places of a component on the other side; the first edge goes to ``cells``, outside."""
    return cells - index if YEE_ON_EDGE[name][d] else cells - 1 - index


def halved(sim):
    """``sim`` with a source beside a plane of symmetry and its image at half their strength each.
    The two together then stand for the source alone in every integral over a symmetric quantity."""
    sources = []
    for source in sim.sources:
        planes = len(beside(sim, source))
        pulse = source.source_time
        sources.append(source if not planes else source.updated_copy(
            source_time=pulse.updated_copy(amplitude=pulse.amplitude * 0.5 ** planes)))
    return sim if all(a is b for a, b in zip(sources, sim.sources)) else sim.updated_copy(sources=sources)
