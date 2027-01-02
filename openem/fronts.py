# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Whether a wave in a nonlinear medium has become too steep for the cells.

Where the speed of a wave depends on its field, the crests run into the troughs, and without dispersion or
loss to hold it up the front becomes a jump after a finite way. From then on the equations have no smooth
solution, and a run gives spikes at the front that depend on the cells. The solvers look at the nonlinear
cells every few hundred steps and say so once (:class:`Front`)."""

from __future__ import annotations

import numpy as np

from openem.cpml import C_0
from openem.shutoff import waveforms

#: The part of the largest field by which the field changes from one cell to the next in a front that is a
#: few cells wide. In the waves that were tried it stays near one half once the front has become a jump.
STEEP = 0.3
#: So many times as much as the waves of the sources themselves change: on coarse cells these are steep too.
#: With fewer than about 25 cells in a wavelength nothing is told.
TIMES = 2.0
#: More than this is no front but a run that diverges, which the solvers see for themselves.
TOO_MUCH = 1.0


class Front:
    """The looks at one run. ``note`` is what it says, ``""`` while the waves are smooth."""

    def __init__(self, sc):
        self.dt, self.note, self.peak = sc.dt, "", 0.0
        #: How many of the smallest cells light in vacuum crosses in a step; in a medium divided by its index
        self.pace = C_0 * sc.dt / min((float(a.dl.min()) for a in sc.grid.axes if a.n > 1), default=np.inf)
        self.own = max((float(np.abs(np.diff(w, axis=0)).max() / np.abs(w).max())
                        for w in waveforms(sc) if np.any(w)), default=np.inf)

    def look(self, step: int, change: float, slowed: float, size: float) -> None:
        """Over the nonlinear cells after ``step`` steps: ``change`` is the largest of what the step has
        changed ``|E|`` by, ``slowed`` the largest of that times the index of the cell, and ``size`` the
        largest ``|E|``."""
        self.peak = max(self.peak, size)
        if self.note or self.peak == 0.0:
            return
        part = slowed / self.peak / self.pace
        if STEEP < part < TOO_MUCH and change > TIMES * self.own * self.peak:
            self.note = (
                f"after step {step} ({1e15 * step * self.dt:.4g} fs) the field in a nonlinear medium changes "
                f"by {100 * part:.0f} % of its largest value from one cell to the next: a front has become a "
                "few cells wide. From here on the fields depend on the mesh. Finer cells only put it off "
                "where no dispersion or loss keeps the front from becoming a jump")
            print(f"[openem] WARNING: {self.note}", flush=True)
