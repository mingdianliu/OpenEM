# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The modes of a guide from its cross-section alone, without a run in time: what a description with ``modes``
(:mod:`openem.spec`) asks for.

    found = guide.solve(spec.build(description))
    found.index                                      # over (frequency, mode)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openem import em
from openem.scene import boundaries, guided
from openem.units import UM

#: Frequencies at which a cross-section is solved, at most: equal steps over the band.
FREQUENCIES = 11
#: dB for a field that falls by a factor e.
DB = 20 * np.log10(np.e)


@dataclass(frozen=True)
class Guided:
    """The modes of a cross-section over the frequencies ``freqs`` (Hz), each array ``(frequency, mode)``.

    Attributes:
        index: The effective index; with the time dependence ``exp(-i w t)`` its imaginary part is the part
            of the loss that the media and the absorbing sides take.
        group_index: Speed of light over the speed of a pulse in the mode.
        loss: All of the loss in dB per metre of the guide, with that of walls of metal; NaN where such walls
            change along the guide.
        te: The share of the first axis across the guide in the transverse electric field.
        area: The effective area in um^2, ``(integral |E|^2)^2 / integral |E|^4``.
        impedance: The line impedance in ohms of a guide with two conductors, else None.
        field: ``|E|`` of every mode at the middle frequency with 1 W, ``(first axis, second axis, mode)``,
            at the crossings of the grid lines ``lines`` (um) of the two axes across the guide.
    """

    freqs: np.ndarray
    index: np.ndarray
    group_index: np.ndarray
    loss: np.ndarray
    te: np.ndarray
    area: np.ndarray
    impedance: np.ndarray | None
    field: np.ndarray
    lines: tuple


def frequencies(freqs) -> np.ndarray:
    """Those of the band that are solved."""
    freqs = np.asarray(freqs, dtype=np.float64)
    return freqs if freqs.size <= FREQUENCIES else np.linspace(freqs.min(), freqs.max(), FREQUENCIES)


def layers(sim, axis: int) -> int:
    """The cells that absorb at the open sides of an axis."""
    sides = sim.boundary_spec.to_list[axis]
    return max(int(getattr(side, "num_layers", 0)) for side in sides)


def nearest(this, freqs, number: int, near: float | None = None, **more) -> list:
    """The modes of a cross-section (:func:`openem.scene.guided.cut`) at every frequency: ``number`` of them,
    those closest to the effective index ``near`` or those below the highest index of the materials. Fewer
    where fewer travel at one of the frequencies."""
    for count in range(number, 0, -1):
        asked = em.ModeSpec(num_modes=count, target_neff=near, track_freq="central", **more)
        try:
            return guided.over_frequencies(this, asked, freqs)
        except ValueError:
            if count == 1:
                raise


def solve(built) -> Guided:
    """The modes that a description asks for. ``built`` is what :func:`openem.spec.build` makes of it."""
    asked, sim = built.spec["modes"], built.sim
    axis = "xyz".index(asked["axis"])
    across = [a for a in range(3) if a != axis]
    size = [0.0 if a == axis else em.inf for a in range(3)]
    freqs = frequencies(built.freqs)
    this = guided.cut(sim, boundaries.build_grid(sim), em.Box(center=sim.center, size=size))
    modes = nearest(this, freqs, asked["number"], asked.get("near_index"), group_index_step=True,
                    num_pml=tuple(layers(sim, a) for a in across))
    impedance = [guided.line_impedance(this, m) for m in modes] if (
        guided.separate_conductors(this) is not None) else None
    middle = modes[freqs.size // 2]
    e, _ = guided.at_crossings(middle)
    size = np.sqrt(np.sum(np.abs(e) ** 2, axis=0))
    swap = this.section.axes[0] > this.section.axes[1]
    lines = [middle.u / UM, middle.v / UM]
    return Guided(
        freqs=freqs, index=np.stack([m.n_eff for m in modes]),
        group_index=np.stack([m.group_index for m in modes]),
        loss=np.stack([DB * guided.attenuation(this, m, f) for m, f in zip(modes, freqs)]),
        te=np.stack([guided.te_fraction(m, axis) for m in modes]),
        area=np.stack([m.effective_area() for m in modes]) / UM ** 2,
        impedance=None if impedance is None else np.stack(impedance),
        field=size.swapaxes(0, 1) if swap else size, lines=tuple(lines[::-1] if swap else lines))
