# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The problems of the throughput benchmark, shared by the runners of all solvers.

Every problem is a cube of ``n**3`` cubic cells, absorber included, so that the same ``n`` means
the same amount of work for every solver. Lengths are given in cells; :data:`CELL` turns them
into metres. A runner builds the problem with the solver's own objects and reports

    throughput = n**3 * steps / seconds          (cell updates per second)

where ``seconds`` is the wall time of the time loop only: no setup, no compilation, no output.
Each solver chooses its own stable time step; the throughput does not depend on it.

The five cases add one cost at a time:

``vacuum``      empty box with perfectly conducting walls: the bare field update
``pml``         the same box with a CPML absorber of :data:`PML` cells on all six faces
``dielectric``  ``pml`` plus a dielectric sphere: inhomogeneous update coefficients
``dispersive``  ``pml`` plus a block of a Lorentz medium: one auxiliary equation per cell there
``monitors``    ``pml`` plus frequency-domain field monitors on three planes

All of them are driven by one electric point dipole (Ez) in the centre with a Gaussian pulse.
"""

from __future__ import annotations

C0 = 299_792_458.0

CELL = 20e-9                              # metres
CELLS_PER_WAVELENGTH = 40                 # in vacuum, at the centre frequency
F0 = C0 / (CELLS_PER_WAVELENGTH * CELL)   # centre frequency of the pulse, Hz
FWIDTH = F0 / 10                          # its width, Hz

PML = 10                                  # absorber thickness in cells

SPHERE_RADIUS = 0.30                      # radius of the dielectric sphere, in units of n cells
SPHERE_EPS = 12.25                        # its relative permittivity

BLOCK_SIDE = 0.50                         # side of the Lorentz block, in units of n cells
LORENTZ_EPS_INF = 2.25                    # eps(f) = eps_inf + d_eps f_p^2 / (f_p^2 - 2j f gamma - f^2)
LORENTZ_DELTA_EPS = 1.0
LORENTZ_F = 1.5 * F0                      # pole frequency f_p, Hz
LORENTZ_GAMMA = 0.05 * F0                 # damping gamma, Hz

NFREQ = 11                                # frequencies of each monitor, evenly over F0 +- FWIDTH

CASES = {
    "vacuum": {"pml": False, "sphere": False, "lorentz": False, "monitors": False},
    "pml": {"pml": True, "sphere": False, "lorentz": False, "monitors": False},
    "dielectric": {"pml": True, "sphere": True, "lorentz": False, "monitors": False},
    "dispersive": {"pml": True, "sphere": False, "lorentz": True, "monitors": False},
    "monitors": {"pml": True, "sphere": False, "lorentz": False, "monitors": True},
}

SIZES = (100, 150, 200, 250, 300, 350, 400, 450, 500, 600)


def package_version(name: str) -> str:
    """Version of an installed package, or ``source`` for one that runs from a checkout."""
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "source"


def monitor_frequencies() -> list:
    """The :data:`NFREQ` frequencies of the monitors, Hz."""
    step = 2 * FWIDTH / (NFREQ - 1)
    return [F0 - FWIDTH + i * step for i in range(NFREQ)]


def record(solver: str, version: str, case: str, n: int, steps: int, seconds: list,
           **extra) -> dict:
    """One line of a result file: the timed repeats of one case at one size."""
    ordered = sorted(seconds)
    median = ordered[len(ordered) // 2] if len(ordered) % 2 else (
        0.5 * (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]))
    work = float(n) ** 3 * steps
    out = {"solver": solver, "version": version, "case": case, "n": n, "cells": n ** 3,
           "steps": steps, "seconds": [round(s, 4) for s in seconds],
           "mcells_per_s": round(work / median / 1e6, 1),
           "mcells_per_s_min": round(work / ordered[-1] / 1e6, 1),
           "mcells_per_s_max": round(work / ordered[0] / 1e6, 1)}
    out.update(extra)
    return out
