# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Simulation -> :class:`~openem.model.Scene`: from geometry and materials to arrays on the grid.

It reads the objects of :mod:`openem.em` and those of Tidy3D, which it tells apart by the names of
their classes (:mod:`~openem.scene.kinds`); importing it does not import tidy3d
(``tests/test_no_tidy3d_leak.py``). Below this layer there is only numpy.

For a ``td.Simulation``, grid generation, geometry rasterization and material painting are not done
here by default: the Tidy3D client has already done them, consistently with its own solver, and the
results are taken as they are. :mod:`~openem.scene.geometry` averages the permittivity at interfaces
for our own objects, and for Tidy3D's when the client's averaging (a licensed add-on) is not
available or when ``OPENEM_SUBPIXEL=native`` asks for it. :mod:`~openem.scene.meshing` lays out the
grid lines of a simulation that comes without a grid, which is the route of :mod:`openem.spec`.

Split by physics, with each piece responsible for failing closed on its own:

- :mod:`~openem.scene.media`        eps and conductivity, material types, PEC, tensors
- :mod:`~openem.scene.weights`      per-cell geometric weights of the media: the fractions of our
                                    own averaging, or solved back out of the client's eps
                                    (arithmetic, harmonic and mixed models)
- :mod:`~openem.scene.poles`        extracting, splitting and artificially damping dispersion poles
- :mod:`~openem.scene.dispersion`   poles -> ADE entry tables, including the mix entries on a
                                    slanted interface
- :mod:`~openem.scene.modulation`   time-modulated media
- :mod:`~openem.scene.nonlinear`    media whose polarization depends on the field strength
- :mod:`~openem.scene.boundaries`   boundary types, CPML coefficients, topology, Absorber
- :mod:`~openem.scene.sources`      one-way plane wave injection, TFSF boxes, point dipoles,
                                    mirroring across a symmetry plane
- :mod:`~openem.scene.waves`        the plane wave of a source: direction, polarization, field
- :mod:`~openem.scene.modes`        mode sources and mode monitors, the ModeSolver route
- :mod:`~openem.scene.guided`       the modes of our own simulation objects, solved by
                                    :mod:`openem.waveguide` and brought to the monitor's power
- :mod:`~openem.scene.mode_ahead`   the modes of the monitors, solved by processes of their own
                                    during the run
- :mod:`~openem.scene.monitors`     flux, frequency-domain field, time-domain field and
                                    projection monitors
- :mod:`~openem.scene.projection`   far-field projection: splitting the near-field surfaces and
                                    the colocated readout
- :mod:`~openem.scene.subpixel`     tidy3d's global local-subpixel switch and the notebook hooks,
                                    and the choice between the client's averaging and our own
- :mod:`~openem.scene.geometry`     our own subpixel-averaged permittivity
- :mod:`~openem.scene.meshing`      our own grid lines for a simulation
- :mod:`~openem.scene.ports`        lumped ports: the resistor and the source on the port cells

Plus four shared pieces that carry no physics: :mod:`~openem.scene.kinds` (which class an object
is of), :mod:`~openem.scene._util` (Yee coordinates, component keys, indices), :mod:`~openem.scene.cache` (hashing and atomic writes for the disk
cache), and :mod:`~openem.scene.normalize_td` (the normalization convention on the readout side).

:mod:`~openem.scene.build` does nothing but assemble them.

**Notebook-side interface**, i.e. what the nb.backend and startup hooks call directly, as opposed
to internal functions:

- ``subpixel.cloud_emulation`` / ``install_notebook_staircase`` (re-exported by media)
- ``modes.amplitudes`` / ``plane_monitor`` / ``mode_solver_data`` / ``memo_eps`` / ``PLANE_SUFFIX``
- ``projection.field_data`` / ``project`` / ``surface_monitors`` / ``normalization``
- ``sources.incident_tables`` (replaying the incident tables for ``model.lossless``)
"""

from openem.model import (
    FieldMonitor,
    FieldTimeMonitor,
    FluxMonitor,
    FluxTimeMonitor,
    PermittivityMonitor,
    PlaneWaveSource,
    PointDipole,
    Scene,
    homogeneous,
    lossless,
)
from openem.scene.build import from_file, from_simulation
from openem.scene.subpixel import require_local_subpixel, set_local_subpixel
from openem.units import UM

__all__ = [
    "Scene", "PlaneWaveSource", "PointDipole",
    "FluxMonitor", "FluxTimeMonitor", "FieldMonitor", "FieldTimeMonitor",
    "PermittivityMonitor",
    "homogeneous", "lossless", "from_simulation", "from_file",
    "set_local_subpixel", "require_local_subpixel", "UM",
]
