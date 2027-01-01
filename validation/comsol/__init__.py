# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Structures from the public application library of COMSOL Multiphysics, as descriptions for OpenEM.

The pages are open to everyone at :func:`page`; each of them gives the dimensions, the materials and
the results of one model. The models here are written from those dimensions, and only the addresses
and the numbers that a page reports are kept (:data:`PUBLISHED`). Lengths are in mm. A model takes
``fine``, by which the cells of its usual mesh are divided, so that the mesh can be refined until the
result stays.

What differs from the pages is the same everywhere unless a model says otherwise:

- where a page bounds the air by a scattering condition, an absorbing layer begins at the same place;
  where it does so by an absorbing shell, the layer stands at a quarter of a wavelength or more;
- a port of a page between the ends of two rods is a strip around them, with no space inside. Here
  the ends of the rods form a small capacitor, which is taken out of the result (:data:`BETWEEN`).
"""

from __future__ import annotations

from validation.comsol import (
    antennas, arrays, axial, beams, boards, bodies, cells, circuits, coupled, designs, devices, fed, filters,
    gratings, guides, harmonics, layers, light, lines, magnets, mockup, modes, networks, optics, outdoors,
    patches, planar, revolved, scattering, tissue)


def page(name: str) -> str:
    """Address of the page of a model: most are of the RF Module, some of the Wave Optics Module."""
    module = "woptics" if name in OPTICS else "rf"
    return f"https://doc.comsol.com/6.4/doc/com.comsol.help.models.{module}.{name}/{name}.html"


#: The models by name, the functions that run an example themselves and give numbers of its own, and
#: what the page of each one reports.
PARTS = (circuits, antennas, arrays, fed, guides, boards, lines, cells, gratings, scattering, modes,
         layers, optics, axial, beams, revolved, light, outdoors, planar, networks, designs, harmonics,
         coupled, filters, patches, bodies, devices, tissue, mockup, magnets)
MODELS = {f.__name__: f for part in PARTS for f in getattr(part, "MODELS", ())}
MEASURES = {f.__name__: f for part in PARTS for f in getattr(part, "MEASURES", ())}
PUBLISHED = {name: told for part in PARTS for name, told in part.PUBLISHED.items()}
#: The options of the runs of a model beside ``fine``, where there is more than one.
SWEEP = {name: runs for part in PARTS for name, runs in getattr(part, "SWEEP", {}).items()}
OPTICS = ("brewster_interface", "graphene_metamaterial_perfect_absorber", "hexagonal_grating",
          "metasurface_beam_deflector", "microstructured_optical_fiber", "plasmonic_wire_grating",
          "slot_waveguide", "spp_otto_kretschmann", *layers.PUBLISHED, *beams.PUBLISHED,
          *(name for name in optics.PUBLISHED if name != "quarter_wave_transformer"),
          "dielectric_slab_waveguide", "step_index_fiber_bend",
          "whispering_gallery_mode_resonator",
          *(name for name in light.PUBLISHED
            if name not in ("cylinder_graphene_cloak", "embedded_scatterer_on_substrate")),
          *coupled.PUBLISHED, *(name for name in planar.PUBLISHED if name not in planar.RADIO),
          "photonic_crystal_filter_optimization", "photonic_crystal_demultiplexer_optimization",
          "second_harmonic_generation_frequency_domain")
BETWEEN = antennas.BETWEEN
