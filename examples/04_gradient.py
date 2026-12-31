#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The derivative of a transmitted power with respect to three dimensions of a structure, by the
adjoint method and by differences.

    python3 examples/04_gradient.py

Scene: a silicon strip waveguide of eps=12.1, 0.5 um wide and 0.22 um thick, with a block of the
same material above it, and PML on all six faces. A ModeSource sends in the fundamental mode, a
ModeMonitor behind the block reads its amplitude, and the objective is the transmitted power
|a(f0)|^2. The parameters are the length and the width of the block and the gap below it.

The adjoint method takes two runs, however many parameters there are: the simulation itself and
one with the mode sent back from the monitor. The check takes two more runs for every parameter.

What to expect: the two columns agree to about 1%, and to 0.003 for the gap, whose derivative is
close to zero here. Two things make the differences, not the adjoint, need care. The runs must have
died out: with the default ``shutoff`` and steps of 4 nm the first two differences are 6% off. And
the steps must be small: when a face moves through a cell, the permittivity of that cell follows
steeply (over the first 4 nm of a cell of 25 nm it falls from 12.1 to 4.4), and over 4 nm the
derivative for the gap comes out as 0.001 instead of -0.11.
"""
import numpy as np

import openem
from openem import em, gradient

F0 = 1.934e14                             # about 1.55 um
START = {"length": 0.40, "width": 0.40, "gap": 0.10}      # um
STEP = 0.0005                             # of the differences, um


def design(p):
    length, width, gap = p
    silicon = em.Medium(permittivity=12.1)
    plane = dict(size=(0, 1.2, 1.2), mode_spec=em.ModeSpec(num_modes=1))
    return em.Simulation(
        size=(2.0, 1.8, 1.8), grid_spec=em.GridSpec.uniform(dl=0.025),
        structures=[
            em.Structure(geometry=em.Box(size=(em.inf, 0.5, 0.22)), medium=silicon),
            em.Structure(geometry=em.Box(center=(0, 0, 0.21 + gap), size=(length, width, 0.2)),
                         medium=silicon)],
        sources=[em.ModeSource(
            center=(-0.6, 0, 0), **plane, direction="+", mode_index=0,
            source_time=em.GaussianPulse(freq0=F0, fwidth=0.1 * F0))],
        monitors=[em.ModeMonitor(center=(0.6, 0, 0), **plane, freqs=[F0], name="out")],
        run_time=6e-13, shutoff=1e-7,        # the differences need a run that has died out
        boundary_spec=em.BoundarySpec.all_sides(em.PML(num_layers=8)))


def power(data):
    return abs(data["out"].amps.sel(direction="+", f=F0, mode_index=0).item()) ** 2


def main():
    start = np.array(list(START.values()))
    value, slope = gradient.value_and_gradient(design, start, power)
    ends = openem.run({f"{name} {sign:+d}": design(start + sign * STEP * row)
                       for name, row in zip(START, np.eye(3)) for sign in (1, -1)})
    print()
    print(f"transmitted power : {value:.6f}")
    print(f"{'per um of':<18}: {'adjoint':>9} {'difference':>11}")
    for name, by_adjoint in zip(START, slope):
        difference = (power(ends[f"{name} +1"]) - power(ends[f"{name} -1"])) / (2 * STEP)
        print(f"{name:<18}: {by_adjoint:>+9.4f} {difference:>+11.4f}")


if __name__ == "__main__":
    main()
