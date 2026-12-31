# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""How a surface between two media that passes through a cell is taken into account."""

from __future__ import annotations

from openem.em.base import Component, component, entry, flag, instance, number


def _fraction(value) -> float:
    out = number(value)
    if not 0 <= out < 1:
        raise ValueError(f"must be at least 0 and below 1, not {out!r}")
    return out


@component
class SubpixelMethod(Component):
    """Any treatment. ``timestep_reduction`` is the part of the time step it gives up."""

    timestep_reduction = 0.0


@component
class Staircasing(SubpixelMethod):
    """Every field component takes the medium at its own position."""


@component
class VolumetricAveraging(SubpixelMethod):
    """The mean permittivity of the volume around the position. It suits a field along the surface:
    with ``staircase_normal_component`` a component less than 60 degrees from the normal takes the
    medium at its own position."""

    staircase_normal_component: bool = entry(flag, True)


@component
class PolarizedAveraging(SubpixelMethod):
    """The mean permittivity along the surface and the harmonic mean across it (A. Farjadpour et
    al., Opt. Lett. 31, 2972 (2006))."""


@component
class PECConformal(SubpixelMethod):
    """The parts of the edges and faces of a cell outside a perfect conductor enter its equations
    (S. Dey and R. Mittra, IEEE Microw. Guided Wave Lett. 7, 273 (1997))."""

    timestep_reduction: float = entry(_fraction, 0.3)
    edge_singularity_correction: bool = entry(flag, True)


@component
class SurfaceImpedance(SubpixelMethod):
    """The surface of a good conductor acts through its impedance."""

    timestep_reduction: float = entry(_fraction, 0.0)


@component
class SubpixelSpec(Component):
    """The treatment for each kind of medium. ``Simulation.subpixel`` takes True for these
    defaults and False for :meth:`staircasing`."""

    dielectric: SubpixelMethod = entry(
        instance("Staircasing", "VolumetricAveraging", "PolarizedAveraging"), PolarizedAveraging())
    metal: SubpixelMethod = entry(instance("Staircasing", "VolumetricAveraging"), Staircasing())
    pec: SubpixelMethod = entry(instance("Staircasing", "PECConformal"), PECConformal())
    pmc: SubpixelMethod = entry(instance("Staircasing"), Staircasing())
    lossy_metal: SubpixelMethod = entry(instance("Staircasing", "SurfaceImpedance"),
                                        SurfaceImpedance())

    @classmethod
    def staircasing(cls) -> "SubpixelSpec":
        """Every medium in steps along the grid."""
        steps = Staircasing()
        return cls(dielectric=steps, metal=steps, pec=steps, pmc=steps, lossy_metal=steps)
