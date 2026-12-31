# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Constants of electromagnetism in the units of the simulation objects: um, seconds, S/um."""

import math

inf = math.inf
#: Speed of light in vacuum, um/s
C_0 = 2.99792458e14
#: Permeability of vacuum, H/um (CODATA 2018)
MU_0 = 1.25663706212e-12
#: Permittivity of vacuum, F/um
EPSILON_0 = 1.0 / (MU_0 * C_0 ** 2)
#: Wave impedance of vacuum, ohm
ETA_0 = math.sqrt(MU_0 / EPSILON_0)
#: The relative permittivity that stands for a perfect electric conductor in sampled arrays
PEC_VAL = -1e8
#: Rounding of single precision. Two positions (um) this close count as the same one where a
#: monitor or a list of grid lines is laid on the grid.
SINGLE_EPS = 2.0 ** -23
