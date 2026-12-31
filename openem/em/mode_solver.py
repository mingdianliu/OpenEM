# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The modes of a waveguide of a simulation, without a run."""

from __future__ import annotations

from openem.em.base import Component, component, entry, flag, instance, one_of
from openem.em.geometry import Box
from openem.em.monitor import ModeSolverMonitor, frequencies
from openem.em.simulation import Simulation


@component
class ModeSolver(Component):
    """The modes on a plane of a simulation, on the grid that a run of it has.

        modes = em.ModeSolver(simulation=sim, plane=em.Box(center=(0, 0, 0), size=(0, 2, 2)),
                              mode_spec=em.ModeSpec(num_modes=2), freqs=[1.934e14]).solve()
        modes.n_eff                          # over (f, mode_index)

    ``plane`` is a box without extent along the axis of the waveguide; ``direction`` the way the
    modes travel along it; ``colocate`` whether all components are given at the crossings of the
    grid lines, or each at its own place.
    """

    simulation: Simulation = entry(instance("Simulation"))
    plane: Box = entry(instance("Box"))
    mode_spec: Component = entry(instance("ModeSpec"))
    freqs: tuple = entry(frequencies)
    direction: str = entry(one_of("+", "-"), "+")
    colocate: bool = entry(flag, True)

    def _check(self) -> None:
        self.monitor                             # refuses what is not a plane

    @property
    def monitor(self) -> ModeSolverMonitor:
        """The monitor that gives the same modes with the results of a run."""
        return ModeSolverMonitor(
            center=self.plane.center, size=self.plane.size, freqs=self.freqs, name="modes",
            mode_spec=self.mode_spec, direction=self.direction, colocate=self.colocate)

    def solve(self):
        """The indices and profiles, as :class:`openem.em.data.ModeSolverData`."""
        from openem.scene import boundaries, guided

        return guided.solver_data(self.simulation, boundaries.build_grid(self.simulation),
                                  self.monitor)
