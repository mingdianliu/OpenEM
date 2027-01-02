# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A simulation described in plain data, the form a person or a chat assistant writes::

    {
      "title": "patch antenna",
      "unit": "mm",
      "frequency": {"min": 4, "max": 12, "unit": "GHz", "points": 161},
      "materials": {"board": {"permittivity": 2.2}},
      "objects": [
        {"name": "substrate", "shape": "box", "center": [0, 0, 0.397],
         "size": [30, 40, 0.794], "material": "board"},
        {"name": "ground", "shape": "box", "center": [0, 0, 0], "size": [30, 40, 0],
         "material": "pec"},
        {"name": "patch", "shape": "box", "center": [0, 4, 0.794], "size": [12.45, 16, 0],
         "material": "pec"}
      ],
      "ports": [{"name": "feed", "center": [0, -12, 0.397], "size": [2.46, 0, 0.794],
                 "voltage_axis": "z", "impedance": 50}],
      "domain": {"padding": 8},
      "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
      "mesh": {"cells_per_wavelength": 20, "min_cells": {"substrate": [0, 0, 3]}}
    }

:func:`normalize` checks such a description and fills in the defaults; it needs nothing but
Python, and its error messages name the entry at fault, so that whoever wrote the description
(a person or a language model) can correct it. :func:`build` turns a description into the
:class:`openem.em.Simulation`, the ports and the frequencies that OpenEM runs, on a grid placed by
OpenEM's own mesh generator.

Lengths are in the unit named by ``unit``. Objects are listed in the order they are placed: where
two overlap, the later one wins. A box may have no thickness along one axis when it is made of a
metal or of a resistive film: that is a sheet. A sheet on the surface of an object stays there
whichever of the two is listed first (:func:`placing_order`).
"""

from __future__ import annotations

import cmath
import copy
import itertools
import json
import math
from dataclasses import dataclass, field

import numpy as np

from openem import films, mesh, oblique, wideband
from openem.ports import ATTRS_KEY, CONFORMAL, CORNERS

__all__ = ["GUIDE", "Built", "SpecError", "bounds", "build", "frequencies", "is_metal",
           "material_label", "normalize", "placing_order", "properties", "surface_resistance"]

#: The format in words, for people and for the language model of the chat interface.
GUIDE = """\
A description is one JSON object. Every length is in the unit named by "unit".

title        text
unit         "nm", "um", "mm" (default), "cm", "m", "mil" or "in"
frequency    {"min": 2, "max": 12, "unit": "GHz", "points": 201}; unit is Hz, kHz, MHz, GHz
             (default) or THz. Or, instead, the free-space wavelength in the length unit:
wavelength   {"min": 1.5, "max": 1.6, "points": 11}
solver       "fdtd" (the default) steps the fields through time and gives the whole band in one run.
             "fem" solves the same description with finite elements, one frequency at a time. Take it
             for narrow bands, high quality factors, low frequencies, round and slanted conductors and
             details far smaller than the wavelength, or to check a result by another method; keep the
             default for wide bands and for structures of many wavelengths. With "fem" the losses follow
             the frequency by themselves, a sheet of a lossy metal is best drawn as a box with the
             thickness of the foil, and there are no ferrites, no dipole sources and no plane waves with a
             "position" in open space (take "box", with objects that end inside the domain). A film with a
             "sheet_resistance" has to end inside the domain or at periodic sides. The entries of "mesh" and
             "run" are its own, and "max_step" for the largest element in and at an object:
             "mesh": {"order": 2, "density": 1, "edges": 2, "finest": 0, "max_elements": 3000000}: the
              order of the elements (1 to 3), a factor by which all of them are made smaller (solve again
              with 1.4 to see how far a result still moves), how many elements there are at a sharp edge of
              a metal across the distance from there to the nearest other edge or conductor, the smallest
              length they get there, and the largest number of elements. Where a mesh is too large, take
              "edges": 1 or a "finest" before anything else, and solve with two values: with "edges": 0
              the S-parameters of a circuit can be wrong altogether;
             "run": {"sweep": 0.001} solves at as many frequencies of the band as it takes until the
              S-parameters move by no more than this anywhere; 0 solves at every one.
materials    {"board": {"permittivity": 4.4, "loss_tangent": 0.02}}; a material has a relative
             permittivity (1 or more) and optionally a loss_tangent or a conductivity in S/m. A
             magnetic one has a relative "permeability" too (default 1) and optionally a
             "magnetic_loss_tangent", the same for the magnetic loss. A ferrite in a static
             magnetic field has {"permittivity": 12.9, "ferrite": {"saturation": 0.3, "field": [0,
             0, 0.2], "line_width": 0.004, "line_width_at": 10}} instead: the saturation
             magnetization, the static field inside the body, along x, y or z, and the full line
             width of the resonance, all in tesla (0.1 is 1000 gauss or oersted); the last is the
             frequency in GHz at which the line width was measured, and both may be left out.
             "air" and "pec" (perfect conductor) always exist. A material can also be written in
             place of its name. A metal at optical frequencies, {"permittivity": -16, "permittivity_imag":
             0.5}, has a permittivity below 1 with the size of its imaginary part: both are those at the
             middle of the band, and away from it the permittivity is that of free charges. Its cells
             are a fifth of the length over which a field fades in it, if mesh.max_step says nothing.
             A material that changes over the band has {"permittivity_table": [[f, real, imaginary],
             ...]}: rows that cover the band, with f in the unit of "frequency", or the free-space
             wavelength where "wavelength" gives the band, and an imaginary part of 0 or more. The
             solver takes the sum of a few resonances that runs through them, and a note says how close.
             A crystal whose axes are x, y and z has one permittivity for each of them: {"permittivity":
             [2.19, 2.31, 2.31]}, and a loss_tangent or a conductivity that is the same for all.
background   the material around the objects, default "air"
objects      a list; where two overlap, the later one wins.
             {"name": "substrate", "shape": "box", "center": [x, y, z], "size": [sx, sy, sz],
              "material": "board"}
             {"shape": "cylinder", "center": [x, y, z], "radius": r, "length": l, "axis": "z",
              "material": ...}
             {"shape": "sphere", "center": [x, y, z], "radius": r, "material": ...}
             {"shape": "polygon", "vertices": [[u, v], ...], "axis": "z", "range": [low, high],
              "material": ...}  the vertices lie in the plane across the axis: [x, y] for axis
              z, [x, z] for axis y, [y, z] for axis x; "range" is the extent along the axis.
              "holes": [[[u, v], ...], ...] cuts outlines out of it.
             {"shape": "mesh", "vertices": [[x, y, z], ...], "faces": [[i, j, k], ...],
              "material": ...}  a body of any form inside a closed surface of triangles; a face
              names its three corners by their place in "vertices", counted from 0.
             A box of a metal may have size 0 along one axis: a sheet, the usual way to write a
             ground plane, a patch or a strip. A cylinder of a metal with length 0 is a disk, and
             a polygon of a metal with "range": [z, z] a sheet of any outline.
             A sheet of a material {"sheet_resistance": 50} (ohm per square) is a resistive film,
             such as a thin-film resistor: it lets a part of the field through. With a
             "sheet_inductance" (henry per square) in series its charges are also slow to follow,
             as in graphene, or in a metal far thinner than its skin depth at optical frequencies.
ports        lumped ports: a voltage source with a series resistance between two conductors,
             {"name": "feed", "center": [x, y, z], "size": [sx, sy, sz], "voltage_axis": "z",
              "impedance": 50}
             The size along voltage_axis is the gap between the two conductors and the port has
             to span it exactly, for example from the ground plane to the strip above it. The
             other two sizes may be 0 (a wire) or the width of the strip.
             On a line that runs across the axes "turn": 30 turns the port by so many degrees
             about its voltage axis (along z from x towards y); "size" is that before the turn.
             And wave ports: the cross-section of a waveguide or a cable, fed with one of its modes,
             {"name": "in", "type": "wave", "center": [x, y, z], "size": [sx, sy, 0],
              "direction": "+"}
             The size along the guide is 0; the two others hold the opening of a hollow guide or a
             cable up to its conductor, or a strip with room around it. "direction" says which way
             along that axis leads into the structure. The port lies where the guide ends, on the
             outside of the model: there the guide is continued through the absorber. "mode" counts
             the modes from 0 (the default), the one with the highest effective index first. A round
             or square guide has pairs of modes with the same index: "polarization", an axis or an
             angle in degrees from the first axis of the plane towards the second (from x towards y
             for a guide along z), is the direction of the mean electric field that the mode of the
             port has, and "mode" the number of the first of the two. Two ports on one plane with
             "polarization" 0 and 90 take the whole pair. Driven "together", the second with a phase
             of -90, they send in a wave that turns to the right (as under "sources") if it runs
             along +x, -y or +z, and to the left otherwise; with 90 it is the other way round. The
             S-parameters refer to the mode; "impedance" (50) is only what a Touchstone file says.
             Instead of "mode", "near_index": 1.2 takes the mode whose effective index lies closest
             to this number: for a wave bound to the surface of a metal, whose index lies above
             those of the materials, where counting does not look.
             With "closed": true the port stands inside the model, as at the foot of a horn in open
             space: the guide ends there on a metal plate that lets the mode out as if the guide
             went on, and it has to keep its cross-section for 7 cells in front of the port.
elements     lumped resistors, inductors and capacitors, flat rectangles between two conductors:
             {"name": "R1", "center": [x, y, z], "size": [sx, sy, 0], "voltage_axis": "x",
              "resistance": 100}
             The size along voltage_axis is the length between the two conductors, one other size
             is 0, and the third is the width. "resistance" is in ohm, "inductance" in henry,
             "capacitance" in farad. Of two or three of them, "connection" says whether they are
             in "series" (the default) or "parallel".
drive        the ports to excite, one run each: a name, a list of names or "all". Default: the
             first port. Driving all ports gives the full S-matrix.
             {"together": [{"port": "x"}, {"port": "y", "amplitude": 1, "phase": -90}]} drives
             several ports in one run, as the elements of an array or the two feeds of a
             circularly polarized antenna are: "amplitude" (1) is that of the source
             against the others, "phase" (0) its lead in degrees at every frequency (in a band of
             up to about 1 to 2.5), and "delay" (0) a time in seconds by which it starts later,
             which steers the beam of an array at all frequencies at once. What comes back at a
             port is then its active reflection. The source of a lumped port is a voltage, 1 for
             1 V, and can give 1 / (8 R) watts; that of a wave port is a wave, 1 for 1 W. For the
             same power from both kinds give a lumped port the amplitude sqrt(8 R).
sources      instead of ports, for scattering and optics:
             {"type": "plane_wave", "axis": "z", "direction": "+", "position": z0,
              "polarization": "x"}
             With "angle": 30, "towards": "x" the wave arrives at an angle: its direction of
              travel is tilted from its axis by so many degrees (up to 80) towards +x, and
              towards -x for a negative angle. The two axes across the wave then have to be
              "periodic". A polarization along "towards" puts the electric field in the plane
              of incidence (p, TM); along the other axis, across it (s, TE). The angle is that
              of the middle of the band: the cells keep one phase between them at every
              frequency, so the wave is steeper at lower frequencies, and a steep angle needs a
              narrow band (an error names the widest one). "towards": 30 in place of an axis is the
              azimuth in degrees of the way it is tilted, from the first of the two axes across
              the wave to the second (from x to y for a wave along z, x to z along y, y to z along
              x). The polarization is then "p" or "s": the electric field in the plane of incidence
              or across it.
             {"type": "plane_wave", "axis": "x", "direction": "+", "polarization": "z",
              "box": "auto"}  the wave that an object in open space scatters: instead of
              starting at a "position" it fills a box around the objects, and outside the box
              there is only what they scatter. A far_field monitor then gives the radar
              cross-section and the scattering and absorption cross-sections. "box": {"center":
              [x, y, z], "size": [sx, sy, sz]} says where the box lies. There is open space
              ("pml") around the objects; an axis across the wave may be "periodic", for
              something without an end that way. "angle" and "towards" tilt the wave as above,
              with "pml" sides as well. Layers across the axis that go through the whole domain
              (a substrate, a metal ground) may cross the box: the wave in it is then the one that
              arrives together with what the layers send back and let through, and the angle is
              the one in the medium that it comes from.
             "polarization": "right" or "left" in place of an axis is a circularly polarized wave:
              with the thumb of that hand along the direction of travel, the electric field turns
              as the fingers do. Diffraction orders then also tell which way they turn.
             {"type": "gaussian_beam", "axis": "z", "direction": "+", "center": [x, y, z0], "waist": 5,
              "polarization": "x"}  a beam that starts from the plane z = z0, with its middle at
              "center": its field falls to 1/e at the distance "waist" from its middle where it is
              narrowest. "focus": 20 puts that place so far ahead along the beam (default 0: on the plane
              itself; a negative number: behind it, so that the beam widens from the start). "angle" and
              "towards" tilt it as a plane wave, here with "pml" on the sides across it. "uniform": "y"
              makes it the same all along y, a "periodic" axis, as in a model of two dimensions. The beam
              carries 1 W, so a flux is a share of its power. Its form holds for a waist wide against the
              wavelength, and is that of the middle of the band.
             {"type": "dipole", "center": [x, y, z], "polarization": "z"}
resonances   {} asks for the frequencies and quality factors of everything that rings in the band, in a
             cavity, a resonator, a filter or a periodic cell (the eigenmodes). It takes no sources
             and no "drive". Ports are allowed: none is driven, each loads the structure with its
             impedance (the quality factor is then the loaded one). The structure is struck by a
             short pulse at six places without symmetry and its ringing is analysed. {"at":
             [[x, y, z], ...]} gives the places (a resonance without a field there is not found),
             "weakest": 1e-4 leaves out what rings weaker than this share of the strongest. Keep the
             band around what is asked for, and set run.time longer to tell two close ones apart or
             to measure a high quality factor. Only field monitors go with it: one at the frequency
             of a resonance, in a run with a source, shows its field.
modes        {"axis": "z"} asks for the modes that travel along a guide (a fibre, a strip, a hollow guide, a
             cable) from its cross-section alone, without a run in time: the effective index, the
             group index, the loss per metre, the effective area, and the line impedance where there
             are two conductors, at up to 11 frequencies of the band, with a picture of the field
             of each at its middle. "position" is the place of the cross-section along "axis"
             (default: the middle of the domain); what the objects do elsewhere along it does not
             matter. "number": 4 modes, those with the highest index first; "near_index": 1.45
             takes those closest to this index instead. The sides across the axis are walls
             ("pec", "pmc") or take what leaks out ("pml"). Leave room around a guide without
             walls: a mode has to fade before it meets a side. It goes with no port, source or
             monitor.
monitors     {"name": "cut", "type": "field", "center": [x, y, z], "size": [sx, 0, sz],
              "frequencies": [f1, f2]}  the field on a plane (one size 0) or in a box, at
              frequencies of the band in its unit (default: the middle of the band)
             {"name": "through", "type": "flux", "center": [x, y, z], "size": [sx, sy, 0]}
             {"name": "orders", "type": "diffraction", "axis": "z", "position": z1,
              "direction": "+"}  for a structure with "periodic" boundaries on the two axes
              across "axis": the power that each diffraction order carries through the plane at
              "position" in the given direction, and the angle of each order, at the
              frequencies of the band (or "frequencies"). The power is a share of that of the
              plane wave, or of the power available from the driven port.
             {"name": "pattern", "type": "far_field", "frequencies": [f1]}  the radiation into
              open space at up to 8 frequencies of the band (default: the middle of the band):
              directivity, gain, radiation efficiency, beamwidths and pattern cuts. It takes no
              center or size: it encloses all objects. There has to be air between the objects
              and the absorber on every open side, except around the guide of a wave port that
              feeds the antenna; a "pec" wall acts as an unbounded ground plane. Layers without
              end (boxes that go beyond the domain on both sides of two axes, where "pml" follows:
              a substrate, a film, a sheet of metal) may cross the domain: the pattern is then the
              one in the half spaces beside them. What runs along them, guided, is not in it. With
              "whole": true the "pec" and "pmc" walls are planes of symmetry instead: the model is
              a half or a quarter of an antenna that radiates to all sides, and pattern, gain and
              efficiency are those of the whole antenna.
domain       {"padding": "auto"}  (default) a quarter wavelength of air around everything;
             {"padding": 10}; {"padding": [[x_low, x_high], [y_low, y_high], [z_low, z_high]]};
             or {"center": [x, y, z], "size": [sx, sy, sz]}
boundaries   {"x": "pml", "y": "pml", "z": ["pec", "pml"]}  per axis "pml" (open space, the
             default), "absorber" (open space too), "pec" (electric wall), "pmc" (magnetic wall) or
             "periodic"; a pair gives the low side and the high side. "absorber" is a "pml" of 30
             cells instead of 12 with a little real loss in them (not the Absorber of openem.em,
             which sends more back): slower, and no field can grow in it.
             Take it on a side where a guide leaves if a run says that its energy rises again.
             "slow_absorber" is that Absorber, whose loss sets in slowly: two wavelengths of the lowest
             frequency deep, and no fewer than 40 cells. Take it on a side
             through which a film with a "permittivity" below 0 leaves that is thinner than 1.5 times its
             skin depth: a wave along such a film can grow in the other two, and a warning says so. It sends
             back more of what meets it at a slant, so leave the other sides as they are.
             "phase": {"x": 90} with ports or a dipole: one cell of a phased array, in which
              each cell along x is driven 90 degrees later than its neighbour on the low side.
              The S-parameters are then those of the element inside the scanned array (its
              active reflection). The array radiates at the angle from the normal whose sine is
              phase / 360 * wavelength / period.
             A cell with periodic sides needs half a wavelength of air or more between the
              structure and an absorber, and a band clear of the frequencies at which a
              diffraction order starts to travel: there its wave runs along the absorber and
              the run does not settle (a warning names those frequencies).
mesh         {"cells_per_wavelength": 20, "min_cells": {"substrate": [0, 0, 3]},
              "max_cells": 50000000}  min_cells asks for a least number of cells across a named
              object along x, y and z (0 asks for nothing). Layers that are thin against the
              wavelength need it: three cells or more across a substrate, and more under a
              narrow strip: the cells between a strip and its ground plane should be no thicker
              than a sixth of the strip width (a warning names the numbers). At the free edge of a
              "pec" sheet or a film the grid line sits a third of a cell inside the sheet, which lets
              the sheet act with its true size; "edge_correction": false puts a line on the edge.
              A gap between two "pec" sheets of one plane (two coupled lines, a slot) gets
              cells of its own that keep its two edges where they are drawn; nothing has to be
              set for it. "gap_cells" asks for a number of cells across it instead (2 or more;
              0 leaves the gap to the other rules). Cells across a gap cannot be thinner than
              the cells across the substrate under it, so refine the substrate first; a warning
              names the number.
              "max_step": {"arm": 0.2} asks for cells no longer than this length (or [x, y, z]) in
              the box around a named object: for slanted and round traces, which min_cells does
              not know the width of. Across a flat object it holds for the cells on its two sides.
              Beside a flat strip far from any other conductor (the arm of a dipole) cells thicker
              than 1.5 times its width are made half its width thick, and a note says so; where a
              strip of that plane has a max_step, the cells are those it asks for.
              "conformal": true puts the round or slanted surface of a metal object with a
              volume (a sphere, a cylinder, a tilted block) where it is drawn instead of on a
              staircase of cells: on the same mesh the error of a conducting sphere is about a
              tenth. That goes for "pec" and for a metal with a conductivity, whose loss is then
              that of the true surface. The time step is 0.7 of the usual one, so a run takes
              about 1.4 times the steps. Flat metal along the grid and sheets are as before.
              "corners": true, which needs "conformal", also takes the field beside the edges of metal
              with a volume as it is there, singular, instead of uniform over a cell: for strips, pins
              and bars drawn with their thickness, whose impedance otherwise comes out some per cent low.
              It holds for the edges of boxes and polygons along x, y or z, and wants cells beside them
              no wider than the metal is thick: a thin foil is better a sheet with a "thickness".
              "one_cell": "z" gives an axis with "periodic" sides a single cell, however fine the
              rest is: for a model of two dimensions, in which nothing changes along that axis.
              Every object goes through the whole domain along it. A wave port that reaches
              across such an axis needs it.
run          {"time": "auto", "shutoff": 1e-8}  time in seconds; the run stops earlier once the
             energy of the field has decayed to the shutoff level, as a fraction of its peak.
             At 1e-8 the S-parameters of the two built-in antennas are within 0.0001 of those of
             a run until 1e-11 is left. 1e-6 saves a quarter to a third of the steps, and they
             are then within 0.003; at the 1e-5 that Tidy3D uses by default, within 0.007.
             "auto" is a limit: 200 periods, and the time that the pulse takes to cross the domain in
             its slowest material and come back. When the time is up before the field has decayed, a
             warning says how much of its energy was left.
"""

#: The width of a "uniform" beam along that axis, in widths across it: without an end.
UNIFORM = 1e6
#: The share of the power of a beam beyond the sides of the domain from which a warning tells it.
BEAM_CUT = 1e-3
#: Default of ``run.shutoff``.
SHUTOFF = 1e-8
#: Micrometres (the length unit of a simulation) per unit of length.
LENGTH = {"nm": 1e-3, "um": 1.0, "mm": 1e3, "cm": 1e4, "m": 1e6, "mil": 25.4, "in": 25400.0}
#: Hertz per unit of frequency.
FREQUENCY = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12}
C0 = 299_792_458.0                       # m/s
EPS0 = 8.8541878128e-12                  # F/m
MU0 = 4e-7 * math.pi                     # H/m
OPEN = ("pml", "absorber", "slow_absorber")    # the kinds of a side that lets waves out
ABSORBER = 30                                  # the cells of the second one
BOUNDARIES = (*OPEN, "pec", "pmc", "periodic")
#: The length of a cross-section whose modes are asked for, in wavelengths.
SLICE = 4e-3
#: The most cells that it may have: 200,000 take about two minutes and 4 GB for six modes.
SLICE_CELLS = 500_000
BUILTIN_MATERIALS = {"air": {"permittivity": 1.0}, "vacuum": {"permittivity": 1.0},
                     "pec": {"pec": True}}
#: A conductivity above this (S/m) makes a material a metal: it may be a sheet. Such a metal is
#: a perfect conductor on the grid, and its faces lose power with the surface resistance its
#: conductivity gives at the middle of the band (:mod:`openem.scene.surface`).
METAL_SIGMA = 1e4
#: The loss at the rim of a foil is worked out for a foil several skin depths thick: below this
#: many skin depths at the low end of the band the builder warns.
FOIL_DEPTHS = 3.0
#: A foil that thin with this many ohm per square or more lets through a share of the field
#: worth a word: two per cent of a wave that meets it head on, 2 Rs / (2 Rs + 377 ohm).
FILM_OHM = 4.0
#: A foil thicker than this part of the width of its narrowest sheet is not thin against it, and
#: the builder warns: the loss at the rim is that of a thin foil.
FOIL_WIDTH = 0.05
#: A box of metal thinner than FOIL_WIDTH of its next size that the grid gives no more cells
#: across than this is a foil drawn with its thickness, and the builder says to draw a sheet.
FOIL_CELLS = 2


#: The power that a plane wave in a box carries through a square metre, in the results of a run.
WAVE_INTENSITY = 1e12
FAR_FIELD_FREQUENCIES = 8      # most frequencies of one far_field monitor
#: The largest angle of a plane wave from its axis, in degrees, at the middle of the band.
ANGLE_MAX = 80.0
#: The ways a plane wave can turn, in place of a polarization along an axis: with the thumb of that hand
#: along the direction of travel, its electric field turns as the fingers do. Such a wave is the sum of two
#: of the intensity :data:`WAVE_INTENSITY`, along two axes, a quarter of a period apart.
TURNS = ("right", "left")
#: An absorber along the axis of a plane wave at an angle gets this many layers over the cosine
#: of the largest angle in the band (and no fewer than Tidy3D's twelve): a wave close to grazing
#: enters the absorber slowly and needs a thicker one for the same reflection.
PML_PER_COSINE = 9.5
#: Cells over the length in which a field falls to 1/e in a metal at optical frequencies.
METAL_CELLS = 5
# A loss tangent is simulated as the conductivity that gives it at the middle of the band, so the
# loss is right there and off towards the edges. In a band wider than this ratio of its highest
# to its lowest frequency (the loss tangent at the low edge is then more than half too large),
# the builder warns and says what the material acts as at the two edges.
LOSS_BAND = 2.0
# A permittivity_table that its sum of resonances misses by more than this share gives a warning.
TABLE_MISSED = 0.03
#: What "loss" may be. "narrowband", the default: every loss is right at the middle of the band
#: (above). "wideband": the losses follow the frequency over the whole band, at the price of a
#: few more values per lossy cell in every time step: a loss tangent stays what it is
#: (:mod:`openem.wideband`, :mod:`openem.scene.wideband`), and the faces of a metal carry its
#: surface impedance, a resistance that grows as the square root of the frequency
#: (:mod:`openem.scene.surface`).
LOSS_MODELS = ("narrowband", "wideband")
#: What "solver" may be: steps in time, the default, or finite elements (:mod:`openem.fem`).
SOLVERS = ("fdtd", "fem")
#: With finite elements the fields are sampled at this many points along the longest side of the domain, and
#: at no fewer than this many to the wavelength in air.
SAMPLES, SAMPLES_PER_WAVELENGTH = 200, 20
#: The entries that only finite elements have, with their defaults, by the part of the description.
ELEMENTS = {"mesh": {"order": 2, "density": 1.0, "edges": 2.0, "finest": 0.0, "max_elements": 3_000_000},
            "run": {"sweep": 1e-3}}
#: The entries that they do not have, with the defaults a normalized description has for them.
OF_CELLS = {"mesh": {"cells_per_wavelength": 20, "min_cells": {}, "grading": 1.4, "max_cells": 50_000_000,
                     "edge_correction": True, "gap_cells": "auto", "conformal": False},
            "run": {"time": "auto", "shutoff": SHUTOFF}}


class SpecError(ValueError):
    """A description that cannot be turned into a simulation. The message names the entry."""


# ---------------------------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------------------------

def _keys(d, path: str, allowed, required=()) -> dict:
    if not isinstance(d, dict):
        raise SpecError(f"{path} must be an object with the entries {sorted(allowed)}")
    extra = sorted(set(d) - set(allowed))
    if extra:
        raise SpecError(f"{path} has unknown entries {extra}; allowed are {sorted(allowed)}")
    missing = [k for k in required if k not in d]
    if missing:
        raise SpecError(f"{path} lacks the entries {missing}")
    return d


def _box_entry(v, path: str):
    """The box of a plane wave: "auto", or its center and size."""
    if v == "auto":
        return v
    _keys(v, path, ("center", "size"), ("center", "size"))
    size = _vec(v["size"], f"{path}.size")
    if not all(x > 0 for x in size):
        raise SpecError(f"{path}.size: every size must be greater than 0")
    return {"center": _vec(v["center"], f"{path}.center"), "size": size}


def _num(v, path: str, low=None, above=None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SpecError(f"{path} must be a number, got {v!r}")
    if low is not None and v < low:
        raise SpecError(f"{path} must be at least {low}, got {v}")
    if above is not None and not v > above:
        raise SpecError(f"{path} must be greater than {above}, got {v}")
    return float(v)


def _vec(v, path: str, n: int = 3, low=None) -> list:
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise SpecError(f"{path} must be a list of {n} numbers, got {v!r}")
    return [_num(x, f"{path}[{i}]", low=low) for i, x in enumerate(v)]


def _choice(v, path: str, options) -> str:
    options = list(options)
    if not isinstance(v, str) or v not in options:
        raise SpecError(f"{path} must be one of {options}, got {v!r}")
    return v


def _name(v, path: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise SpecError(f"{path} must be a non-empty text")
    return v.strip()


def _material(v, path: str, known: dict):
    """A material: the name of a known one, or its properties."""
    if isinstance(v, str):
        if v not in known:
            raise SpecError(f"{path}: unknown material {v!r}; known are {sorted(known)}. Define "
                            "it under \"materials\" or give its properties in place of the name")
        return v
    _keys(v, path, ("permittivity", "permittivity_imag", "conductivity", "loss_tangent", "pec", "thickness",
                    "solve_inside", "permeability", "magnetic_loss_tangent", "ferrite",
                    "sheet_resistance", "sheet_inductance", "permittivity_table"))
    if v.get("pec"):
        if set(v) - {"pec"}:
            raise SpecError(f"{path}: a perfect conductor takes no other property")
        return {"pec": True}
    if "permittivity_imag" in v:
        if set(v) != {"permittivity", "permittivity_imag"}:
            raise SpecError(f"{path}: permittivity_imag goes with the permittivity alone")
        out = {"permittivity": _num(v["permittivity"], f"{path}.permittivity"),
               "permittivity_imag": _num(v["permittivity_imag"], f"{path}.permittivity_imag", low=0.0)}
        if not any(out.values()):
            raise SpecError(f"{path}: a permittivity of 0 has no wave in it: give one with a loss")
        return out
    if "permittivity_table" in v:
        if set(v) != {"permittivity_table"}:
            raise SpecError(f"{path}: a permittivity_table holds the losses as well, and takes no other "
                            "property")
        return {"permittivity_table": _rows_of_table(v["permittivity_table"], f"{path}.permittivity_table")}
    if isinstance(v.get("permittivity"), (list, tuple)):
        if more := sorted(set(v) - {"permittivity", "loss_tangent", "conductivity"}):
            raise SpecError(f"{path}: a permittivity for each axis goes with a loss_tangent or a "
                            f"conductivity, and not with {', '.join(more)}")
        each = _vec(v["permittivity"], f"{path}.permittivity")
        out = _material({**v, "permittivity": min(each)}, path, known)
        if out.get("conductivity", 0.0) >= METAL_SIGMA:
            raise SpecError(f"{path}: a metal has no permittivity for each axis")
        return {**out, "permittivity": each}
    if isinstance(v.get("permittivity"), (int, float)) and v["permittivity"] < 1.0:
        raise SpecError(f"{path}.permittivity must be at least 1, got {v['permittivity']:g}: a metal "
                        "at optical frequencies, whose permittivity is below 1, also needs permittivity_imag")
    if "sheet_resistance" in v or "sheet_inductance" in v:
        if "sheet_resistance" not in v or set(v) - {"sheet_resistance", "sheet_inductance"}:
            raise SpecError(f"{path}: a resistive film takes no property but its sheet_resistance, in ohm "
                            "per square, and perhaps a sheet_inductance, in henry per square")
        if "sheet_inductance" not in v:
            return {"sheet_resistance": _num(v["sheet_resistance"], f"{path}.sheet_resistance", above=0.0)}
        return {"sheet_resistance": _num(v["sheet_resistance"], f"{path}.sheet_resistance", low=0.0),
                "sheet_inductance": _num(v["sheet_inductance"], f"{path}.sheet_inductance", above=0.0)}
    out = {"permittivity": _num(v.get("permittivity", 1.0), f"{path}.permittivity", low=1.0)}
    if "conductivity" in v and "loss_tangent" in v:
        raise SpecError(f"{path}: give the conductivity (S/m) or the loss tangent, not both")
    if "conductivity" in v:
        out["conductivity"] = _num(v["conductivity"], f"{path}.conductivity", low=0.0)
    if "loss_tangent" in v:
        out["loss_tangent"] = _num(v["loss_tangent"], f"{path}.loss_tangent", low=0.0)
    if "permeability" in v:
        out["permeability"] = _num(v["permeability"], f"{path}.permeability", above=0.0)
    if "magnetic_loss_tangent" in v:
        if out.get("conductivity", 0.0) >= METAL_SIGMA:
            raise SpecError(f"{path}.magnetic_loss_tangent: a metal (a conductivity of {METAL_SIGMA:g} "
                            "S/m or more) takes a permeability, but no magnetic loss of its own")
        out["magnetic_loss_tangent"] = _num(v["magnetic_loss_tangent"],
                                            f"{path}.magnetic_loss_tangent", low=0.0)
    if "ferrite" in v:
        if out.get("conductivity", 0.0) >= METAL_SIGMA or {"permeability", "magnetic_loss_tangent"} & set(v):
            raise SpecError(f"{path}.ferrite goes with a permittivity and its loss: the ferrite has a "
                            "permeability and a magnetic loss of its own")
        out["ferrite"] = _ferrite(v["ferrite"], f"{path}.ferrite")
    if "thickness" in v:
        if out.get("conductivity", 0.0) < METAL_SIGMA:
            raise SpecError(f"{path}.thickness is the thickness of the foil that a sheet of a "
                            f"metal stands for: it goes with a conductivity of {METAL_SIGMA:g} "
                            "S/m or more")
        out["thickness"] = _num(v["thickness"], f"{path}.thickness", above=0.0)
    if v.get("solve_inside"):
        if out.get("conductivity", 0.0) < METAL_SIGMA or "thickness" in out:
            raise SpecError(f"{path}.solve_inside asks for the field inside a body of metal: it goes with a "
                            f"conductivity of {METAL_SIGMA:g} S/m or more and without a thickness, which "
                            "belongs to sheets")
        out["solve_inside"] = True
    return out


def _rows_of_table(v, path: str) -> list:
    """The rows [frequency or wavelength, real part, imaginary part] of a permittivity, checked."""
    if not isinstance(v, (list, tuple)) or len(v) < 2:
        raise SpecError(f"{path} must list at least two rows [f, real, imaginary]")
    rows = [_vec(row, f"{path}[{i}]") for i, row in enumerate(v)]
    if any(b[0] <= a[0] for a, b in itertools.pairwise(rows)) or rows[0][0] <= 0:
        raise SpecError(f"{path}: the first numbers of its rows must be above 0 and increase")
    for i, (_, real, imag) in enumerate(rows):
        if imag < 0 or not (real or imag):
            raise SpecError(f"{path}[{i}]: the imaginary part must be 0 or more, which is a loss, and the "
                            "permittivity not 0")
    return rows


def _ferrite(v, path: str) -> dict:
    """The properties of a ferrite in a static field, in tesla and GHz."""
    _keys(v, path, ("saturation", "field", "line_width", "line_width_at"), ("saturation", "field"))
    out = {"saturation": _num(v["saturation"], f"{path}.saturation", above=0.0),
           "field": _vec(v["field"], f"{path}.field")}
    if sum(h != 0 for h in out["field"]) != 1:
        raise SpecError(f"{path}.field must lie along x, y or z: exactly one of its entries is not 0")
    if ("line_width" in v) != ("line_width_at" in v):
        raise SpecError(f"{path}: line_width and line_width_at, the frequency in GHz at which it was "
                        "measured, go together")
    if "line_width" in v:
        out["line_width"] = _num(v["line_width"], f"{path}.line_width", low=0.0)
        out["line_width_at"] = _num(v["line_width_at"], f"{path}.line_width_at", above=0.0)
    return out


def _metal(mat, known: dict) -> bool:
    props = known[mat] if isinstance(mat, str) else mat
    return bool(props.get("pec")) or props.get("conductivity", 0.0) >= METAL_SIGMA


def _band(spec: dict) -> dict:
    """The frequency band, given as frequencies or as free-space wavelengths."""
    if ("frequency" in spec) == ("wavelength" in spec):
        raise SpecError("give the band once: either \"frequency\" {min, max, unit, points} or "
                        "\"wavelength\" {min, max, points} in the length unit")
    key = "frequency" if "frequency" in spec else "wavelength"
    b = _keys(spec[key], key, ("min", "max", "unit", "points"), ("min", "max"))
    lo, hi = _num(b["min"], f"{key}.min", above=0.0), _num(b["max"], f"{key}.max", above=0.0)
    if hi < lo:
        raise SpecError(f"{key}.max must not be below {key}.min")
    points = b.get("points", 101 if hi > lo else 1)
    if isinstance(points, bool) or not isinstance(points, int) or not 1 <= points <= 20001:
        raise SpecError(f"{key}.points must be a whole number between 1 and 20001")
    if hi == lo and points != 1:
        raise SpecError(f"{key}: a single frequency takes points = 1")
    out = {"min": lo, "max": hi, "points": points}
    if key == "frequency":
        out["unit"] = _choice(b.get("unit", "GHz"), "frequency.unit", FREQUENCY)
    elif "unit" in b:
        raise SpecError("wavelength takes no unit of its own: it is in the length unit")
    return out


def sheet_axis(o: dict) -> int | None:
    """The axis (0, 1, 2) along which an object of a normalized description has no thickness;
    None for an object with a volume."""
    if o["shape"] == "box":
        return o["size"].index(0) if 0 in o["size"] else None
    if "axis" not in o:
        return None
    flat = (o["shape"] == "cylinder" and o["length"] == 0
            or o["shape"] == "polygon" and o["range"][0] == o["range"][1])
    return "xyz".index(o["axis"]) if flat else None


def _surface(vertices, faces, path: str) -> dict:
    """The corners and the triangles of a closed surface, checked."""
    for name, rows, least in (("vertices", vertices, "four [x, y, z] points"),
                              ("faces", faces, "four [i, j, k] triangles")):
        if not isinstance(rows, (list, tuple)) or len(rows) < 4:
            raise SpecError(f"{path}.{name} must list at least {least}")
    points = [_vec(p, f"{path}.vertices[{i}]") for i, p in enumerate(vertices)]
    sides = {}
    for i, face in enumerate(faces):
        if (not isinstance(face, (list, tuple)) or len(face) != 3
                or any(type(v) is not int or not 0 <= v < len(points) for v in face)):
            raise SpecError(f"{path}.faces[{i}] must be the places in \"vertices\" of its three "
                            f"corners, whole numbers from 0 to {len(points) - 1}")
        for a, b in zip(face, (*face[1:], face[0])):
            side = tuple(sorted((tuple(points[a]), tuple(points[b]))))
            sides[side] = sides.get(side, 0) + 1
    open_sides = sum(n % 2 for (a, b), n in sides.items() if a != b)
    if open_sides:
        raise SpecError(f"{path}: {open_sides} sides of its triangles have no triangle on the other "
                        "side, so the surface encloses no body: close it")
    return {"vertices": points, "faces": [list(face) for face in faces]}


def _outline(points, path: str) -> list:
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        raise SpecError(f"{path} must list at least three [u, v] points")
    return [_vec(p, f"{path}[{i}]", n=2) for i, p in enumerate(points)]


def _object(o, path: str, known: dict) -> dict:
    if not isinstance(o, dict) or "shape" not in o:
        raise SpecError(f"{path} must be an object with a \"shape\": box, cylinder, sphere, "
                        "polygon or mesh")
    shape = _choice(o["shape"], f"{path}.shape", ("box", "cylinder", "sphere", "polygon", "mesh"))
    common = ("name", "shape", "material")
    out = {"shape": shape}
    if shape == "box":
        _keys(o, path, common + ("center", "size"), ("center", "size", "material"))
        out["center"], out["size"] = _vec(o["center"], f"{path}.center"), _vec(
            o["size"], f"{path}.size", low=0.0)
    elif shape == "cylinder":
        _keys(o, path, common + ("center", "radius", "length", "axis"),
              ("center", "radius", "length", "material"))
        out["center"] = _vec(o["center"], f"{path}.center")
        out["radius"] = _num(o["radius"], f"{path}.radius", above=0.0)
        out["length"] = _num(o["length"], f"{path}.length", low=0.0)
        out["axis"] = _choice(o.get("axis", "z"), f"{path}.axis", "xyz")
    elif shape == "sphere":
        _keys(o, path, common + ("center", "radius"), ("center", "radius", "material"))
        out["center"] = _vec(o["center"], f"{path}.center")
        out["radius"] = _num(o["radius"], f"{path}.radius", above=0.0)
    elif shape == "mesh":
        _keys(o, path, common + ("vertices", "faces"), ("vertices", "faces", "material"))
        out.update(_surface(o["vertices"], o["faces"], path))
    else:
        _keys(o, path, common + ("vertices", "axis", "range", "holes"),
              ("vertices", "range", "material"))
        out["vertices"] = _outline(o["vertices"], f"{path}.vertices")
        holes = o.get("holes", [])
        if not isinstance(holes, (list, tuple)):
            raise SpecError(f"{path}.holes must be a list of outlines, each a list of [u, v] points")
        if holes:
            out["holes"] = [_outline(h, f"{path}.holes[{i}]") for i, h in enumerate(holes)]
        out["axis"] = _choice(o.get("axis", "z"), f"{path}.axis", "xyz")
        out["range"] = _vec(o["range"], f"{path}.range", n=2)
        if out["range"][1] < out["range"][0]:
            raise SpecError(f"{path}.range must run from the lower to the higher end")
    out["material"] = _material(o["material"], f"{path}.material", known)
    if shape == "box" and sum(s == 0 for s in out["size"]) > 1:
        raise SpecError(f"{path}.size: at most one of the three sizes may be zero")
    flat = sheet_axis(out)
    props = known[out["material"]] if isinstance(out["material"], str) else out["material"]
    film = "sheet_resistance" in props
    if flat is not None and not film and not _metal(out["material"], known):
        raise SpecError(f"{path}: only a metal can be a sheet without thickness, or a film with a "
                        f"sheet_resistance; give {'xyz'[flat]} a size, or use the material \"pec\"")
    if film and flat is None:
        raise SpecError(f"{path}: a material with a sheet_resistance is a film: give the object no thickness "
                        "along one axis")
    if flat is not None and props.get("solve_inside"):
        raise SpecError(f"{path}: a sheet without thickness has no inside; give {'xyz'[flat]} a size, or "
                        "a material with \"thickness\" in place of \"solve_inside\"")
    if "name" in o:
        out["name"] = _name(o["name"], f"{path}.name")
    return out


def _wave_port(p, path: str) -> dict:
    """A port on the cross-section of a guide."""
    _keys(p, path, ("name", "type", "center", "size", "direction", "mode", "near_index", "impedance",
                    "closed", "polarization"),
          ("name", "center", "size", "direction"))
    out = {"name": _name(p["name"], f"{path}.name"), "type": "wave",
           "center": _vec(p["center"], f"{path}.center"),
           "size": _vec(p["size"], f"{path}.size", low=0.0),
           "direction": _choice(p["direction"], f"{path}.direction", "+-"),
           "mode": p.get("mode", 0), "impedance": _num(p.get("impedance", 50.0), f"{path}.impedance",
                                                       above=0.0)}
    if out["size"].count(0.0) != 1:
        raise SpecError(f"{path}.size: a wave port is a plane across the guide, so the size along the "
                        "guide is 0 and the two others are greater than 0")
    if isinstance(out["mode"], bool) or not isinstance(out["mode"], int) or out["mode"] < 0:
        raise SpecError(f"{path}.mode counts the modes of the guide from 0, got {out['mode']!r}")
    if p.get("near_index") is not None:
        if "mode" in p:
            raise SpecError(f"{path}: give the \"mode\" by its number or by an index that it lies near "
                            "(\"near_index\"), not both")
        del out["mode"]
        out["near_index"] = _num(p["near_index"], f"{path}.near_index", above=0.0)
    if not isinstance(p.get("closed", False), bool):
        raise SpecError(f"{path}.closed is true or false, got {p['closed']!r}")
    if p.get("closed"):
        out["closed"] = True
    if "polarization" in p:
        if p.get("closed"):
            raise SpecError(f"{path}: a port that is \"closed\" lets out one mode only, so it has no "
                            "\"polarization\"")
        if "near_index" in out:
            raise SpecError(f"{path}: \"polarization\" picks one of a pair of modes, which is given by the "
                            "number of its first one (\"mode\"), not by \"near_index\"")
        across = [a for a, size in zip("xyz", out["size"]) if size]
        out["polarization"] = (_choice(p["polarization"], f"{path}.polarization", across)
                               if isinstance(p["polarization"], str)
                               else _num(p["polarization"], f"{path}.polarization"))
    return out


#: What an element may be made of, in the units of the description.
PARTS = ("resistance", "inductance", "capacitance")


def _element(e, path: str, n: int) -> dict:
    """A lumped resistor, inductor or capacitor, or two or three of them connected."""
    _keys(e, path, ("name", "center", "size", "voltage_axis", "connection") + PARTS,
          ("center", "size", "voltage_axis"))
    out = {"name": _name(e.get("name", f"element {n + 1}"), f"{path}.name"),
           "center": _vec(e["center"], f"{path}.center"),
           "size": _vec(e["size"], f"{path}.size", low=0.0),
           "voltage_axis": _choice(e["voltage_axis"], f"{path}.voltage_axis", "xyz"),
           **{part: _num(e[part], f"{path}.{part}", above=0.0) for part in PARTS if part in e}}
    parts = [part for part in PARTS if part in e]
    if not parts:
        raise SpecError(f"{path} needs a resistance (ohm), an inductance (H) or a capacitance (F)")
    if not out["size"]["xyz".index(out["voltage_axis"])] > 0:
        raise SpecError(f"{path}.size: the size along the voltage axis ({out['voltage_axis']}) is "
                        "the length of the element and must be greater than 0")
    if 0 not in out["size"]:
        raise SpecError(f"{path}.size: an element is a flat rectangle, so one of the sizes across "
                        f"{out['voltage_axis']} must be 0")
    if len(parts) > 1:
        out["connection"] = _choice(e.get("connection", "series"), f"{path}.connection",
                                    ("series", "parallel"))
    elif "connection" in e:
        raise SpecError(f"{path}.connection is for an element with two or three parts")
    return out


def _sides(v, path: str) -> list:
    """Two boundary names, for the low and the high side of an axis."""
    pair = [v, v] if isinstance(v, str) else v
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise SpecError(f"{path} must be one of {list(BOUNDARIES)} or a pair [low side, high side]")
    pair = [_choice(b, f"{path}[{i}]", BOUNDARIES) for i, b in enumerate(pair)]
    if ("periodic" in pair) and pair[0] != pair[1]:
        raise SpecError(f"{path}: a periodic axis is periodic on both sides")
    return pair


def _modes(v, out: dict) -> dict:
    _keys(v, "modes", ("axis", "position", "number", "near_index"), ("axis",))
    if out["ports"] or out["sources"] or out.get("elements"):
        raise SpecError("modes are those of a cross-section alone: leave out ports, elements and sources")
    got = {"axis": _choice(v["axis"], "modes.axis", "xyz"), "number": v.get("number", 4)}
    if isinstance(got["number"], bool) or not isinstance(got["number"], int) or not 1 <= got["number"] <= 50:
        raise SpecError(f"modes.number is a whole number from 1 to 50, got {got['number']!r}")
    if v.get("position") is not None:
        got["position"] = _num(v["position"], "modes.position")
    if v.get("near_index") is not None:
        got["near_index"] = _num(v["near_index"], "modes.near_index", above=0.0)
    return got


def _sides_of_modes(out: dict) -> None:
    """The sides of a cross-section: those across the axis as they are given, and along it none."""
    axis = out["modes"]["axis"]
    for a in "xyz".replace(axis, ""):
        pair = out["boundaries"][a]
        if "periodic" in pair and out["mesh"].get("one_cell") != a:
            raise SpecError(f"modes: boundaries.{a} is periodic, which a cross-section can be only along an "
                            f"axis in which nothing changes (mesh.one_cell: \"{a}\")")
        if "slow_absorber" in pair:
            raise SpecError(f"modes: boundaries.{a} is {pair}: a cross-section ends in a \"pml\", and "
                            "nothing can grow in it, for it has no time")
        if set(pair) & set(OPEN) and ("pec" in pair or set(pair) == {"pml", "absorber"}):
            raise SpecError(f"modes: boundaries.{a} is {pair}. The two sides of a cross-section absorb alike, "
                            "or one of them and the other is a \"pmc\" wall, or both are walls")
    out["boundaries"][axis] = ["periodic", "periodic"]


def _resonances(v, out: dict) -> dict:
    _keys(v, "resonances", ("at", "weakest"))
    if out["sources"]:
        raise SpecError("resonances are looked for without sources: what rings by itself")
    band = out.get("frequency") or out.get("wavelength")
    if not band["max"] > band["min"]:
        raise SpecError("resonances are looked for in a band: give a lowest and a highest frequency")
    at = v.get("at", "auto")
    if at != "auto":
        if not isinstance(at, (list, tuple)) or not 1 <= len(at) <= 32:
            raise SpecError("resonances.at must list 1 to 32 places [x, y, z]")
        at = [_vec(p, f"resonances.at[{i}]") for i, p in enumerate(at)]
    weakest = _num(v.get("weakest", 1e-4), "resonances.weakest", above=0.0)
    if weakest >= 1:
        raise SpecError("resonances.weakest is a share of the strongest resonance, below 1")
    return {"at": at, "weakest": weakest}


def _periodic_parts(out: dict, phase: dict) -> None:
    """Check what only periodic boundaries can carry (a plane wave at an angle, a phase between
    cells, diffraction orders) against the boundaries of the half-made description ``out``, and
    keep the phases that are not zero in ``out["boundaries"]["phase"]``, in degrees."""
    bnd = out["boundaries"]

    def across(axis: str) -> list:
        return [a for a in "xyz" if a != axis]

    waves = [(i, s) for i, s in enumerate(out["sources"]) if s["type"] == "plane_wave"]
    for i, s in waves:
        for a in "xyz" if "box" in s else "":
            if not set(bnd[a]) <= set(OPEN) and (a == s["axis"] or bnd[a][0] != "periodic"):
                raise SpecError(
                    f'sources[{i}]: a plane wave in a box needs open space around it: "pml" or '
                    f'"absorber" along its axis, and one of them or "periodic" across it; boundaries.{a} is '
                    f'{bnd[a]}')
        if "angle" not in s or "box" in s:
            continue
        if "slow_absorber" in bnd[s["axis"]]:
            raise SpecError(f'sources[{i}]: a "slow_absorber" along {s["axis"]} sends much of a wave at an '
                            'angle back: take "pml"')
        open_axes = [a for a in across(s["axis"]) if bnd[a][0] != "periodic"]
        if open_axes:
            raise SpecError(
                f"sources[{i}]: a plane wave at an angle needs \"periodic\" boundaries on the "
                f"two axes across it, {across(s['axis'])}; boundaries.{open_axes[0]} is "
                f"{bnd[open_axes[0]]}")
        if len(out["sources"]) > 1:
            raise SpecError(f"sources[{i}]: a plane wave at an angle has to be the only source, "
                            "because it sets the phase between the cells")
    for i, s in enumerate(out["sources"]):
        for a in across(s["axis"]) if s["type"] == "gaussian_beam" else ():
            if (bnd[a][0] == "periodic") != (a == s.get("uniform")):
                raise SpecError(
                    f'sources[{i}]: a "periodic" axis repeats a beam from cell to cell, so the beam '
                    f'has to be "uniform" along it, and along no other axis; boundaries.{a} is {bnd[a]}')
    kept = {}
    for a, v in phase.items():
        degrees = _num(v, f"boundaries.phase.{a}")
        if bnd[a][0] != "periodic":
            raise SpecError(f"boundaries.phase.{a}: only a \"periodic\" axis has a phase "
                            f"between its cells; boundaries.{a} is {bnd[a]}")
        if degrees % 360.0:
            kept[a] = degrees
    if kept and waves:
        raise SpecError(
            "boundaries.phase: with a plane wave the phase between the cells follows from the "
            'wave. Give the wave an "angle" (and "towards") instead of a phase')
    if kept:
        bnd["phase"] = kept
    for i, m in enumerate(out["monitors"]):
        if m["type"] != "diffraction":
            continue
        open_axes = [a for a in across(m["axis"]) if bnd[a][0] != "periodic"]
        if open_axes:
            raise SpecError(
                f"monitors[{i}]: diffraction orders exist where the two axes across the "
                f"monitor, {across(m['axis'])}, are \"periodic\"; boundaries.{open_axes[0]} is "
                f"{bnd[open_axes[0]]}")
        if not out["ports"] and not waves:
            raise SpecError(f"monitors[{i}]: a diffraction monitor gives shares of the power "
                            "of a plane wave or of a driven port; this simulation has neither")


def _tilted_entry(s: dict, path: str, axis: str, what: str) -> dict:
    """The entries "angle" and "towards" of the source ``s`` along ``axis``, checked; nothing for one head
    on, which is written without them."""
    angle = _num(s.get("angle", 0.0), f"{path}.angle")
    if abs(angle) > ANGLE_MAX:
        raise SpecError(f"{path}.angle: {what} may be tilted {ANGLE_MAX:g} degrees "
                        f"from its axis at most, got {angle:g}")
    towards = s.get("towards")
    if isinstance(towards, str):
        if _choice(towards, f"{path}.towards", "xyz") == axis:
            raise SpecError(f"{path}.towards: {what} is tilted towards one of the two "
                            "axes across its own")
    elif "towards" in s:
        towards = _num(towards, f"{path}.towards") % 360.0
    if angle == 0.0:
        return {}
    if "towards" not in s:
        raise SpecError(f'{path}: {what} at an angle needs "towards", the axis '
                        "its direction of travel is tilted towards")
    return {"angle": angle, "towards": towards}


def _across(s: dict, path: str) -> str:
    """The polarization of the plane wave ``s`` whose other entries are checked: an axis, a sense of rotation,
    or, for a wave that is tilted towards an angle in degrees, "p" or "s"."""
    given, towards = s["polarization"], s.get("towards")
    if towards is not None and not isinstance(towards, str):
        if given in (("x", "y", "z") if s.get("angle", 0.0) else ("p", "s")):
            raise SpecError(
                f'{path}: with "towards" in degrees the polarization of a tilted wave is "p" (the '
                'electric field in the plane of incidence), "s" (across it), "right" or "left"; '
                "without a tilt it is an axis")
    elif given in ("p", "s"):
        if towards is None:
            raise SpecError(f'{path}: the polarization "{given}" needs "towards", '
                            "which gives the plane of incidence")
        return towards if given == "p" else next(a for a in "xyz" if a not in (s["axis"], towards))
    return given


def _beam(s: dict, path: str) -> dict:
    """The source "gaussian_beam" ``s`` of a description, checked and with its defaults."""
    _keys(s, path, ("type", "axis", "direction", "center", "waist", "focus", "polarization", "angle",
                    "towards", "uniform"), ("axis", "center", "waist", "polarization"))
    src = {"type": "gaussian_beam", "axis": _choice(s["axis"], f"{path}.axis", "xyz"),
           "direction": _choice(s.get("direction", "+"), f"{path}.direction", "+-"),
           "center": _vec(s["center"], f"{path}.center"),
           "waist": _num(s["waist"], f"{path}.waist", above=0.0),
           "focus": _num(s.get("focus", 0.0), f"{path}.focus"),
           "polarization": _choice(s["polarization"], f"{path}.polarization", "xyz")}
    if src["polarization"] == src["axis"]:
        raise SpecError(f"{path}: the polarization of a beam is across its axis")
    if "towards" in s:
        _choice(s["towards"], f"{path}.towards", "xyz")
    src.update(_tilted_entry(s, path, src["axis"], "a beam"))
    if "uniform" in s:
        if _choice(s["uniform"], f"{path}.uniform", "xyz") in (src["axis"], src.get("towards")):
            raise SpecError(f"{path}.uniform: a beam can only be the same along an axis that it does not "
                            "travel along")
        src["uniform"] = s["uniform"]
    return src


def normalize(spec: dict) -> dict:
    """The description with every default filled in, after checking all of it.

    Raises:
        SpecError: something is missing, misspelt or out of range; the message says what.
    """
    _keys(spec, "the description",
          ("title", "unit", "frequency", "wavelength", "loss", "solver", "background", "materials",
           "objects", "elements", "ports", "drive", "sources", "resonances", "modes", "monitors", "domain",
           "boundaries", "mesh", "run"),
          ("objects",))
    out: dict = {"title": str(spec.get("title", "simulation"))[:200],
                 "unit": _choice(spec.get("unit", "mm"), "unit", LENGTH)}
    out["frequency" if "frequency" in spec else "wavelength"] = _band(spec)
    # the default is left out, so that a description without the entry stays as it was
    if _choice(spec.get("loss", LOSS_MODELS[0]), "loss", LOSS_MODELS) != LOSS_MODELS[0]:
        out["loss"] = spec["loss"]
    fem = _choice(spec.get("solver", SOLVERS[0]), "solver", SOLVERS) == "fem"
    if fem:
        out["solver"] = "fem"

    known = copy.deepcopy(BUILTIN_MATERIALS)
    mats = spec.get("materials", {})
    if not isinstance(mats, dict):
        raise SpecError("materials must be an object: {name: {permittivity, ...}}")
    for name, props in mats.items():
        _name(name, "a material name")
        if isinstance(props, str):
            raise SpecError(f"materials.{name} must give properties, not another name")
        known[name] = _material(props, f"materials.{name}", known)
    out["materials"] = {k: v for k, v in known.items() if k not in BUILTIN_MATERIALS}
    out["background"] = _material(spec.get("background", "air"), "background", known)
    _tables_cover(out, properties(out["background"], out), "background")
    if "sheet_resistance" in properties(out["background"], out):
        raise SpecError("the background cannot be a resistive film")
    if by_axis(properties(out["background"], out)):
        raise SpecError("the background has one permittivity for all directions")
    if _metal(out["background"], known):
        raise SpecError("the background cannot be a metal. For a hollow in metal, list a block "
                        "of the metal as an object and the hollow after it; for a box with "
                        'conducting walls, set the boundaries to "pec"')

    objs = spec["objects"]
    if not isinstance(objs, (list, tuple)) or not objs:
        raise SpecError("objects must list at least one object")
    out["objects"] = [_object(o, f"objects[{i}]", known) for i, o in enumerate(objs)]
    for i, o in enumerate(out["objects"]):
        name = o["material"] if isinstance(o["material"], str) else f"objects[{i}].material"
        _tables_cover(out, properties(o["material"], out), name)
    names = [o["name"] for o in out["objects"] if "name" in o]
    if len(set(names)) != len(names):
        raise SpecError(f"object names must be unique, got {names}")

    out["ports"] = []
    for i, p in enumerate(spec.get("ports", []) or []):
        path = f"ports[{i}]"
        if isinstance(p, dict) and _choice(p.get("type", "lumped"), f"{path}.type",
                                           ("lumped", "wave")) == "wave":
            out["ports"].append(_wave_port(p, path))
            continue
        _keys(p, path, ("name", "type", "center", "size", "voltage_axis", "impedance", "turn"),
              ("name", "center", "size", "voltage_axis"))
        port = {"name": _name(p["name"], f"{path}.name"),
                "center": _vec(p["center"], f"{path}.center"),
                "size": _vec(p["size"], f"{path}.size", low=0.0),
                "voltage_axis": _choice(p["voltage_axis"], f"{path}.voltage_axis", "xyz"),
                "impedance": _num(p.get("impedance", 50.0), f"{path}.impedance", above=0.0)}
        if not port["size"]["xyz".index(port["voltage_axis"])] > 0:
            raise SpecError(f"{path}.size: the size along the voltage axis "
                            f"({port['voltage_axis']}) is the gap between the two conductors and "
                            "must be greater than 0")
        if _num(p.get("turn", 0.0), f"{path}.turn"):
            port["turn"] = float(p["turn"])
        out["ports"].append(port)
    pnames = [p["name"] for p in out["ports"]]
    if len(set(pnames)) != len(pnames):
        raise SpecError(f"port names must be unique, got {pnames}")
    if spec.get("resonances") is not None:
        if spec.get("drive"):
            raise SpecError("resonances are looked for with no port driven: leave out \"drive\". The ports "
                            "load the structure")
        out["drive"] = []
    else:
        out["drive"] = _drive(spec.get("drive", pnames[:1]), out["ports"])

    elements = [_element(e, f"elements[{i}]", i)
                for i, e in enumerate(spec.get("elements", []) or [])]
    if len({e["name"] for e in elements}) != len(elements):
        raise SpecError(f"element names must be unique, got {[e['name'] for e in elements]}")
    if elements:
        out["elements"] = elements

    out["sources"] = []
    for i, s in enumerate(spec.get("sources", []) or []):
        path = f"sources[{i}]"
        kind = _choice(s.get("type") if isinstance(s, dict) else None, f"{path}.type",
                       ("plane_wave", "gaussian_beam", "dipole"))
        if kind == "gaussian_beam":
            src = _beam(s, path)
        elif kind == "plane_wave":
            _keys(s, path, ("type", "axis", "direction", "position", "box", "polarization", "angle",
                            "towards"),
                  ("axis", "polarization"))
            if ("position" in s) == ("box" in s):
                raise SpecError(f'{path}: a plane wave takes either "position", the plane that a wave '
                                'across the whole domain starts from, or "box" ("auto" or {center, '
                                "size}), which holds the wave around an object that scatters it")
            src = {"type": kind, "axis": _choice(s["axis"], f"{path}.axis", "xyz"),
                   "direction": _choice(s.get("direction", "+"), f"{path}.direction", "+-"),
                   **({"position": _num(s["position"], f"{path}.position")} if "position" in s else
                      {"box": _box_entry(s["box"], f"{path}.box")}),
                   "polarization": _choice(s["polarization"], f"{path}.polarization",
                                           ("x", "y", "z", "p", "s", *TURNS))}
            if src["polarization"] == src["axis"]:
                raise SpecError(f"{path}: the polarization of a plane wave is across its axis")
            src.update(_tilted_entry(s, path, src["axis"], "a plane wave"))
            src["polarization"] = _across(s, path)
        else:
            _keys(s, path, ("type", "center", "polarization"), ("center", "polarization"))
            src = {"type": kind, "center": _vec(s["center"], f"{path}.center"),
                   "polarization": _choice(s["polarization"], f"{path}.polarization", "xyz")}
        out["sources"].append(src)
    for i, s in enumerate(out["sources"]):
        if s["type"] == "dipole" or "box" in s:
            continue
        w = "xyz".index(s["axis"])
        at = s["position"] if "position" in s else s["center"][w]
        for o in out["objects"]:
            if by_axis(properties(o["material"], out)) and bounds(o)[0][w] < at < bounds(o)[1][w]:
                raise SpecError(f"sources[{i}]: it starts at {s['axis']} = {at:g}, inside "
                                f"{o.get('name', 'an object')!r}, whose permittivity is not the same in all "
                                "directions. Let it start in front of that")
    if out.get("loss") == "wideband" and any(by_axis(m) and m.get("loss_tangent") for m in (
            properties(o["material"], out) for o in out["objects"])):
        raise SpecError('"loss": "wideband" takes no loss_tangent beside a permittivity for each axis')
    if any("box" in s for s in out["sources"]) and len(out["sources"]) > 1:
        raise SpecError("sources: a plane wave in a box has to be the only source, because the "
                        "cross-sections are those of the objects in this wave alone")
    if out["ports"] and out["sources"]:
        raise SpecError("a simulation is driven either through ports or by sources, not both")
    if spec.get("modes") is not None:
        if spec.get("resonances") is not None or spec.get("drive") or spec.get("monitors"):
            raise SpecError("modes are those of a cross-section alone: leave out resonances, drive and "
                            "monitors")
        out["modes"] = _modes(spec["modes"], out)
    elif spec.get("resonances") is not None:
        out["resonances"] = _resonances(spec["resonances"], out)
    elif not out["ports"] and not out["sources"]:
        raise SpecError("nothing drives the simulation: add a port (a feed between two "
                        "conductors), a source (plane_wave, gaussian_beam or dipole), or ask for the "
                        "\"resonances\" or the \"modes\" of a cross-section")

    out["monitors"] = []
    for i, m in enumerate(spec.get("monitors", []) or []):
        path = f"monitors[{i}]"
        kind = _choice(m.get("type") if isinstance(m, dict) else None, f"{path}.type",
                       ("field", "flux", "far_field", "diffraction"))
        if kind == "far_field":
            _keys(m, path, ("name", "type", "frequencies", "whole"), ("name",))
            mon = {"name": _name(m["name"], f"{path}.name"), "type": kind}
            if m.get("whole", False) not in (True, False):
                raise SpecError(f"{path}.whole must be true or false")
            if m.get("whole"):
                mon["whole"] = True
        elif kind == "diffraction":
            _keys(m, path, ("name", "type", "axis", "position", "direction", "frequencies"),
                  ("name", "axis", "position"))
            mon = {"name": _name(m["name"], f"{path}.name"), "type": kind,
                   "axis": _choice(m["axis"], f"{path}.axis", "xyz"),
                   "position": _num(m["position"], f"{path}.position"),
                   "direction": _choice(m.get("direction", "+"), f"{path}.direction", "+-")}
        else:
            _keys(m, path, ("name", "type", "center", "size", "frequencies"),
                  ("name", "center", "size"))
            mon = {"name": _name(m["name"], f"{path}.name"), "type": kind,
                   "center": _vec(m["center"], f"{path}.center"),
                   "size": _vec(m["size"], f"{path}.size", low=0.0)}
        if kind == "flux" and sum(s == 0 for s in mon["size"]) != 1:
            raise SpecError(f"{path}.size: a flux monitor is a plane, with exactly one size of 0")
        if "frequencies" in m:
            fr = m["frequencies"]
            most = FAR_FIELD_FREQUENCIES if kind == "far_field" else 64
            if not isinstance(fr, (list, tuple)) or not fr or len(fr) > most:
                raise SpecError(f"{path}.frequencies must list 1 to {most} values of the band")
            mon["frequencies"] = [_num(f, f"{path}.frequencies[{k}]", above=0.0)
                                  for k, f in enumerate(fr)]
        out["monitors"].append(mon)
        if "resonances" in out and kind != "field":
            raise SpecError(f"{path}: with \"resonances\" only field monitors make sense: nothing but the "
                            "ringing of the structure is recorded")
    mnames = [m["name"] for m in out["monitors"]]
    if len(set(mnames)) != len(mnames):
        raise SpecError(f"monitor names must be unique, got {mnames}")

    dom = spec.get("domain", {"padding": "auto"})
    _keys(dom, "domain", ("center", "size", "padding"))
    if ("size" in dom) == ("padding" in dom):
        raise SpecError("domain takes either {center, size} or {padding} (air around the objects)")
    if "size" in dom:
        out["domain"] = {"center": _vec(dom.get("center", [0, 0, 0]), "domain.center"),
                         "size": _vec(dom["size"], "domain.size", low=0.0)}
        if not all(s > 0 for s in out["domain"]["size"]):
            raise SpecError("domain.size: every size must be greater than 0")
    elif dom["padding"] == "auto":
        out["domain"] = {"padding": "auto"}
    else:
        pad = dom["padding"]
        pad = [pad] * 3 if not isinstance(pad, (list, tuple)) else list(pad)
        if len(pad) != 3:
            raise SpecError("domain.padding must be one number, three numbers, or three "
                            "[low side, high side] pairs")
        out["domain"] = {"padding": [
            _vec(p, f"domain.padding[{i}]", n=2, low=0.0) if isinstance(p, (list, tuple))
            else [_num(p, f"domain.padding[{i}]", low=0.0)] * 2 for i, p in enumerate(pad)]}

    bnd = spec.get("boundaries", {})
    _keys(bnd, "boundaries", ("x", "y", "z", "phase"))
    out["boundaries"] = {a: _sides(bnd.get(a, "pml"), f"boundaries.{a}") for a in "xyz"}
    _periodic_parts(out, _keys(bnd.get("phase", {}), "boundaries.phase", "xyz"))

    msh = spec.get("mesh", {})
    _keys(msh, "mesh", ("cells_per_wavelength", "min_cells", "max_step", "grading", "max_cells",
                        "edge_correction", "gap_cells", "conformal", "corners", "one_cell",
                        *ELEMENTS["mesh"]))
    if not isinstance(msh.get("edge_correction", True), bool):
        raise SpecError("mesh.edge_correction must be true or false")
    if not isinstance(msh.get("conformal", False), bool):
        raise SpecError("mesh.conformal must be true or false")
    if not isinstance(msh.get("corners", False), bool):
        raise SpecError("mesh.corners must be true or false")
    if msh.get("corners") and not msh.get("conformal"):
        raise SpecError("mesh.corners needs mesh.conformal to be true as well: it corrects the same cells")
    gap_cells = msh.get("gap_cells", "auto")
    if gap_cells != "auto" and (isinstance(gap_cells, bool) or not isinstance(gap_cells, int)
                                or gap_cells < 0 or gap_cells == 1):
        raise SpecError('mesh.gap_cells must be "auto" or a whole number, 2 or more (0 switches '
                        "the rule off)")
    for key in ("min_cells", "max_step"):
        if not isinstance(msh.get(key) or {}, dict):
            raise SpecError(f'mesh.{key} goes by objects: {{"name of the object": value}}')
    min_cells = {}
    for name, v in (msh.get("min_cells") or {}).items():
        if name not in names:
            raise SpecError(f"mesh.min_cells names the object {name!r}, which is not among the "
                            f"named objects {names}")
        cells = [v] * 3 if not isinstance(v, (list, tuple)) else list(v)
        if len(cells) != 3 or any(isinstance(c, bool) or not isinstance(c, int) or c < 0
                                  for c in cells):
            raise SpecError(f"mesh.min_cells.{name} must be a whole number or three of them "
                            "(x, y, z; 0 asks for nothing)")
        min_cells[name] = cells
    steps = {}
    for name, v in (msh.get("max_step") or {}).items():
        if name not in names:
            raise SpecError(f"mesh.max_step names the object {name!r}, which is not among the "
                            f"named objects {names}")
        steps[name] = [_num(c, f"mesh.max_step.{name}", above=0.0)
                       for c in (v if isinstance(v, (list, tuple)) else [v] * 3)]
        if len(steps[name]) != 3:
            raise SpecError(f"mesh.max_step.{name} must be a length or three of them (x, y, z)")
    out["mesh"] = {
        "cells_per_wavelength": _num(msh.get("cells_per_wavelength", 20), "mesh.cells_per_wavelength",
                                     low=4.0),
        "min_cells": min_cells,
        "grading": _num(msh.get("grading", 1.4), "mesh.grading", low=1.0),
        "max_cells": int(_num(msh.get("max_cells", 50_000_000), "mesh.max_cells", low=1000)),
        "edge_correction": msh.get("edge_correction", True),
        "gap_cells": gap_cells,
        "conformal": msh.get("conformal", False),
        **({"corners": True} if msh.get("corners") else {}),
        **({"max_step": steps} if steps else {})}
    if msh.get("one_cell") is not None:
        axis = out["mesh"]["one_cell"] = _choice(msh["one_cell"], "mesh.one_cell", "xyz")
        if out["boundaries"][axis][0] != "periodic":
            raise SpecError("mesh.one_cell: an axis of one cell has \"periodic\" sides; "
                            f"boundaries.{axis} is {out['boundaries'][axis]}")

    if "modes" in out:
        _sides_of_modes(out)

    run = spec.get("run", {})
    _keys(run, "run", ("time", "shutoff", *ELEMENTS["run"]))
    time = run.get("time", "auto")
    out["run"] = {"time": time if time == "auto" else _num(time, "run.time", above=0.0),
                  "shutoff": _num(run.get("shutoff", SHUTOFF), "run.shutoff", low=0.0)}
    if "resonances" in out:                                  # the record is used to its end
        out["run"]["shutoff"] = 0.0
    if fem:
        _for_elements(out, msh, run)
    else:
        for path, part in (("mesh", msh), ("run", run)):
            for key in ELEMENTS[path]:
                if key in part:
                    raise SpecError(f'{path}.{key} is for finite elements: give "solver": "fem", or leave '
                                    "it out")
    return out


def _for_elements(out: dict, msh: dict, run: dict) -> None:
    """Refuse what finite elements do not do yet, and add their own entries to ``out``."""
    dipoles, sides = any(s["type"] == "dipole" for s in out["sources"]), out["boundaries"]
    used = [properties(what, out) for what in (*(o["material"] for o in out["objects"]), out["background"])]
    for wrong, what in (
            (any("ferrite" in p for p in used), "ferrites"),
            (any(by_axis(p) for p in used), "a permittivity for each axis"),
            (dipoles, "a dipole source: drive the structure through a port"),
            (any(s["type"] == "gaussian_beam" for s in out["sources"]), "a Gaussian beam"),
            (any("position" in s and any("pml" in sides[a] for a in "xyz" if a != s["axis"])
                 for s in out["sources"]),
             'a plane wave that starts from a plane in open space: give it a "box" around the objects'),
            ("modes" in out, "the modes of a cross-section"),
            *((any(kind in sides[a] for a in "xyz"), f'{told} "{kind}": take "pml", in which nothing can '
               "grow at one frequency after another")
              for kind, told in (("absorber", "an"), ("slow_absorber", "a"))),
            (any(p.get("type") != "wave" and 0.0 not in p["size"] for p in out["ports"]),
             "a lumped port with a volume: make one of its sizes across the voltage 0")):
        if wrong:
            raise SpecError(f'"solver": "fem" does not have {what}. Or leave "solver" out, which solves '
                            "this with FDTD")
    for path, part in (("mesh", out["mesh"]), ("run", out["run"])):
        for key, usual in OF_CELLS[path].items():
            if part[key] != usual and not (key == "shutoff" and "resonances" in out):
                raise SpecError(f'{path}.{key} is for the cells and time steps of FDTD and means nothing to '
                                '"solver": "fem": leave it out. Its elements follow every surface and shrink '
                                'at the edges of metals by themselves; "max_step" and "density" make them '
                                'smaller')
    given = {**ELEMENTS["mesh"], **{key: msh[key] for key in ELEMENTS["mesh"] if key in msh}}
    if given["order"] not in (1, 2, 3) or isinstance(given["order"], bool):
        raise SpecError("mesh.order must be 1, 2 or 3")
    out["mesh"].update(order=int(given["order"]), density=_num(given["density"], "mesh.density", above=0.0),
                       edges=_num(given["edges"], "mesh.edges", low=0.0),
                       finest=_num(given["finest"], "mesh.finest", low=0.0),
                       max_elements=int(_num(given["max_elements"], "mesh.max_elements", low=1000)))
    out["run"]["sweep"] = _num(run.get("sweep", ELEMENTS["run"]["sweep"]), "run.sweep", low=0.0)


def for_solver(spec: dict, solver: str) -> tuple[dict, dict]:
    """A description for the other solver, ``"fdtd"`` or ``"fem"``, and the entries left out of it, as in a
    description: those that only the cells of FDTD, or only finite elements, have, and ``mesh.max_step``. Both
    have that one, but not with the same lengths: a few elements do where the field needs ten cells, and
    elements as small as cells can be fifty times as many as it takes."""
    if solver not in SOLVERS:
        raise SpecError(f"solver must be one of {sorted(SOLVERS)}")
    out, left = copy.deepcopy(spec), {}
    other = spec.get("solver", "fdtd") != solver
    out.pop("solver", None)
    if solver != "fdtd":
        out["solver"] = solver
    for path, keys in (ELEMENTS if solver == "fdtd" else OF_CELLS).items():
        part = out.get(path)
        for key in (*keys, *(("max_step",) if other and path == "mesh" else ())):
            if isinstance(part, dict) and key in part:
                left.setdefault(path, {})[key] = part.pop(key)
    return out, left


def frequencies(spec: dict) -> np.ndarray:
    """The frequencies of a normalized description, in Hz, increasing."""
    if "frequency" in spec:
        b = spec["frequency"]
        return np.linspace(b["min"], b["max"], b["points"]) * FREQUENCY[b["unit"]]
    b = spec["wavelength"]
    metres = LENGTH[spec["unit"]] * 1e-6
    return np.sort(C0 / (np.linspace(b["min"], b["max"], b["points"]) * metres))


# ---------------------------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------------------------

@dataclass
class Built:
    """What a description stands for.

    Attributes:
        spec: The normalized description.
        sim: The :class:`openem.em.Simulation`: geometry, boundaries, monitors and grid, and the
            sources when the description has any. Ports are not attached yet;
            :func:`openem.rf.solve` does it.
        ports: The :class:`openem.rf.LumpedPort` and :class:`openem.rf.WavePort` objects, in um.
        drive: Names of the ports to drive, one run each, or all in one run with ``feeds``.
        feeds: Where the ports are driven together, ``{"feeds": ..., "delays": ...}`` as
            :func:`openem.rf.solve_together` takes them; otherwise empty.
        freqs: Frequencies in Hz.
        scale: Micrometres per unit of length of the description.
        notes: What the builder decided on its own, in plain sentences.
        warnings: What looks wrong although it can be built, in plain sentences.
        far_fields: One record per ``far_field`` monitor: the box whose faces record the field
            and the conducting walls that are replaced by images (see :func:`far_field_box`). With a
            plane wave in a box also ``wave``: its ``axis``, ``direction`` and intensity ``w_per_m2``, and
            ``taken``, the name of the flux monitor around the objects. Over layers without end also
            ``layers`` (see :func:`_over_layers`).
        fem: With ``"solver": "fem"`` what the description asks of :func:`openem.fem.run`; otherwise empty.
        mesh_asks: What the warnings on the mesh say to set, as entries of ``mesh`` in the description:
            ``min_cells`` and ``max_step`` of objects, and ``gap_cells``. Empty where the cells hold every conductor.
        side_asks: The same for the sides, as entries of ``boundaries``: ``"slow_absorber"`` where a thin film of
            metal or a crystal leaves the domain.
    """

    spec: dict
    sim: object
    ports: list
    drive: list
    freqs: np.ndarray
    scale: float
    notes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    far_fields: list = field(default_factory=list)
    fem: dict = field(default_factory=dict)
    feeds: dict = field(default_factory=dict)
    mesh_asks: dict = field(default_factory=dict)
    side_asks: dict = field(default_factory=dict)


def bounds(o: dict) -> tuple[np.ndarray, np.ndarray]:
    """Bounding box of an object of a normalized description, in its unit."""
    shape = o["shape"]
    if shape == "box":
        c, s = np.array(o["center"]), np.array(o["size"])
        return c - s / 2, c + s / 2
    if shape == "sphere":
        c = np.array(o["center"])
        return c - o["radius"], c + o["radius"]
    if shape == "mesh":
        v = np.array(o["vertices"])
        return v.min(axis=0), v.max(axis=0)
    w = "xyz".index(o["axis"])
    lo, hi = np.empty(3), np.empty(3)
    if shape == "cylinder":
        c = np.array(o["center"])
        lo[:], hi[:] = c - o["radius"], c + o["radius"]
        lo[w], hi[w] = c[w] - o["length"] / 2, c[w] + o["length"] / 2
    else:
        v = np.array(o["vertices"])
        p, q = [d for d in range(3) if d != w]
        lo[p], lo[q] = v.min(axis=0)
        hi[p], hi[q] = v.max(axis=0)
        lo[w], hi[w] = o["range"]
    return lo, hi


def _flat_faces(o: dict, axis: int) -> tuple:
    """Where the flat faces of an object with a volume cross ``axis``: none for a sphere, for a
    mesh and for a cylinder or a polygon along another axis."""
    if o["shape"] != "box" and ("axis" not in o or "xyz".index(o["axis"]) != axis):
        return ()
    lo, hi = bounds(o)
    return (lo[axis], hi[axis]) if hi[axis] > lo[axis] else ()


def _on_surface(spec: dict) -> dict:
    """``{i: j}`` for every metal sheet ``i`` that lies in the plane of a flat face of a later
    object ``j`` that is not a metal, where the two meet; ``j`` is the last such object."""
    objects, out = spec["objects"], {}
    for i, sheet in enumerate(objects):
        axis = sheet_axis(sheet)
        if axis is None:
            continue
        lo, hi = bounds(sheet)
        for j in range(i + 1, len(objects)):
            other = objects[j]
            if is_metal(other["material"], spec) or sheet_axis(other) is not None:
                continue                                   # sheet on sheet: nothing is lost
            o_lo, o_hi = bounds(other)
            tol = 1e-9 * max(np.abs([lo, hi, o_lo, o_hi]).max(), 1e-30)
            meet = all(min(hi[d], o_hi[d]) - max(lo[d], o_lo[d]) > tol
                       for d in range(3) if d != axis)
            if meet and any(abs(f - lo[axis]) <= tol for f in _flat_faces(other, axis)):
                out[i] = j
    return out


def _edges_of_films(sim):
    """A copy of ``sim`` in which the current along the free edge of a film finds as much of it as was drawn:
    the last grid line stands for the film from the middle of one cell to the middle of the next, and gets the
    part of this that the film covers. What lies on the second line before an absorbing layer or beyond it
    runs on through the layer, so there the film stays as it is."""
    from openem import em
    from openem.scene import ends, meshing

    strips, runs_on = {}, ends.runs_on(sim)
    for i, d, low, high, along in meshing.film_edges(sim):
        x, st = np.asarray(sim.grid.boundaries.to_dict["xyz"[d]]), sim.structures[i]
        middle = np.concatenate([x[:1], (x[1:] + x[:-1]) / 2, x[-1:]])
        cell = np.diff(middle)
        share = np.clip(np.minimum(high, middle[1:]) - np.maximum(low, middle[:-1]), 0, None) / cell
        n = next(a for a in range(3) if st.geometry.bounds[0][a] == st.geometry.bounds[1][a])
        within = (x > runs_on.get((d, 0), -np.inf)) & (x < runs_on.get((d, 1), np.inf))
        for j in np.flatnonzero((share > 1e-6) & (share < 1 - 1e-6) & within):
            lo, hi = np.zeros(3), np.zeros(3)
            lo[n] = hi[n] = st.geometry.bounds[0][n]
            lo[d], hi[d] = x[j] - 1e-3 * cell[j], x[j] + 1e-3 * cell[j]
            lo[3 - n - d], hi[3 - n - d] = along
            strips.setdefault(i, []).append(em.Structure(
                geometry=em.Box.from_bounds(lo, hi), medium=_part_of_film(st.medium, share[j]),
                name=st.name))
    return sim.updated_copy(structures=[s for i, st in enumerate(sim.structures)
                                        for s in (st, *strips.get(i, ()))]) if strips else sim


def _part_of_film(film, share: float):
    """A film that carries this share of the current."""
    from openem import em

    def less(m):
        if isinstance(m, em.Drude):
            return em.Drude(eps_inf=m.eps_inf, coeffs=[(f * math.sqrt(share), rate) for f, rate in m.coeffs])
        return em.Medium(conductivity=m.conductivity * share)
    return em.Medium2D(ss=less(film.ss), tt=less(film.tt))


def placing_order(spec: dict) -> list:
    """Indices of the objects of a normalized description in the order they are placed.

    That is the order they are listed in, with one exception. A metal sheet that lies in the
    plane of a flat face of an object with a volume lies on that object: a ground plane under a
    board, a strip on it. Placed as listed, a sheet that is listed before the object would be
    replaced by the surface of the object, and a line would lose its ground. Such a sheet is
    placed right after the object instead. An object listed after a sheet that reaches through
    the plane of the sheet still replaces the part of the sheet inside it.
    """
    after = _on_surface(spec)
    return sorted(range(len(spec["objects"])),
                  key=lambda i: (after[i], 1, i) if i in after else (i, 0, i))


def properties(mat, spec: dict) -> dict:
    """The properties of a material of a normalized description, given by name or in place."""
    if isinstance(mat, str):
        return BUILTIN_MATERIALS.get(mat) or spec["materials"][mat]
    return mat


def by_axis(mat: dict) -> bool:
    """Whether the properties of a material hold a permittivity for each axis."""
    return isinstance(mat.get("permittivity"), list)


def _tables_cover(spec: dict, p: dict, name: str) -> None:
    """Refuse a material whose table ends within the band."""
    if rows := p.get("permittivity_table"):
        band = spec.get("frequency") or spec["wavelength"]
        if rows[0][0] > band["min"] * (1 + 1e-9) or rows[-1][0] < band["max"] * (1 - 1e-9):
            raise SpecError(f"{name}: its permittivity_table goes from {rows[0][0]:g} to {rows[-1][0]:g}, and "
                            f"the band from {band['min']:g} to {band['max']:g}: it has to cover the band")


def _table(p: dict, spec: dict) -> tuple:
    """``(frequencies in Hz, increasing, complex permittivity)`` of a material given by a table."""
    at, real, imag = np.array(p["permittivity_table"]).T
    eps = real + 1j * imag
    if "frequency" in spec:
        return at * FREQUENCY[spec["frequency"]["unit"]], eps
    return (C0 / (at * LENGTH[spec["unit"]] * 1e-6))[::-1], eps[::-1]


def _permittivity_at(p: dict, spec: dict, freq: float) -> complex:
    """The relative permittivity that the properties of a material name for a frequency, without what a
    loss tangent or a conductivity adds."""
    if "permittivity_table" in p:
        return complex(np.interp(freq, *_table(p, spec)))
    return complex(p.get("permittivity", 1.0), p.get("permittivity_imag", 0.0))


def solved_inside(mat, spec: dict) -> bool:
    """Whether a material is a metal whose inside is part of the grid: its current spreads over the
    cells there, in place of a surface resistance on the faces of a perfect conductor."""
    return bool(properties(mat, spec).get("solve_inside"))


def fades_over(mat, spec: dict, freq: float) -> float | None:
    """The length over which a field falls to 1/e in a metal at optical frequencies, in um, and None for
    any other material."""
    p = properties(mat, spec)
    if by_axis(p):
        return None
    eps = _permittivity_at(p, spec, freq)
    fades = cmath.sqrt(eps).imag
    return C0 * 1e6 / (2 * math.pi * freq * fades) if eps.real < 1.0 and fades else None


def is_metal(mat, spec: dict) -> bool:
    """Whether a material is a conductor: one that may be a sheet and that a port may end on."""
    p = properties(mat, spec)
    return bool(p.get("pec")) or p.get("conductivity", 0.0) >= METAL_SIGMA


def surface_resistance(conductivity: float, freq: float) -> float:
    """Surface resistance of a good conductor in ohm per square, ``sqrt(pi f mu0 / sigma)``, for
    a conductivity in S/m and a frequency in Hz."""
    return math.sqrt(math.pi * freq * MU0 / conductivity)


def material_label(mat) -> str:
    """A short name for a material: its own name, or its properties when it has none."""
    if isinstance(mat, str):
        return mat
    if mat.get("pec"):
        return "pec"
    if "sheet_resistance" in mat:
        more = f" and {mat['sheet_inductance']:g} henry" if "sheet_inductance" in mat else ""
        return f"film of {mat['sheet_resistance']:g} ohm{more} per square"
    extra = "".join(f", {k.replace('_', ' ')} {mat[k]:g}"
                    for k in ("permittivity_imag", "loss_tangent", "conductivity", "thickness",
                              "permeability", "magnetic_loss_tangent") if mat.get(k))
    extra += ", solved inside" if mat.get("solve_inside") else ""
    extra += f", a ferrite of {mat['ferrite']['saturation']:g} T" if mat.get("ferrite") else ""
    if rows := mat.get("permittivity_table"):
        return f"permittivity from a table of {len(rows)} rows"
    eps = mat.get("permittivity", 1.0)
    return f"permittivity {', '.join(f'{e:g}' for e in eps) if by_axis(mat) else f'{eps:g}'}{extra}"


def _medium(mat, spec: dict, band: tuple[float, float]):
    """The medium of a material in the band ``(lowest, highest frequency)``. A loss
    tangent becomes the conductivity that gives it at the middle of the band, marked as such
    when the description asks for losses over the whole band. A metal with a
    finite conductivity becomes a lossy metal: a perfect conductor on the grid whose faces lose
    power with the surface resistance at the middle of the band (with the surface impedance
    over the whole band when the description asks for that), and whose sheets lose at their
    rims as a foil of its thickness does when it has one. A permittivity below 1 is that of free
    charges which have it at the middle of the band, and a table one of a few resonances."""
    from openem import em
    from openem.em.fitted import fit

    p = properties(mat, spec)
    if p.get("pec"):
        return em.PECMedium()
    if "sheet_resistance" in p:
        if inert := p.get("sheet_inductance"):               # 1 / (R + j w L) is the current of free charges
            turn = 2 * math.pi
            rate = max(p["sheet_resistance"] / inert / turn, 1e-9 * band[0])     # a film without loss
            film = em.Drude(coeffs=[(math.sqrt(1 / (inert * em.EPSILON_0)) / turn, rate)])
        else:
            film = em.Medium(conductivity=1 / p["sheet_resistance"])           # of the surface, in S
        return em.Medium2D(ss=film, tt=film)
    if is_metal(mat, spec) and not solved_inside(mat, spec):
        foil = {"thickness": p["thickness"] * LENGTH[spec["unit"]]} if "thickness" in p else {}
        return em.LossyMetalMedium(conductivity=p["conductivity"] * 1e-6,       # S/m -> S/um
                                   permeability=p.get("permeability", 1.0), frequency_range=band, **foil)
    if by_axis(p):
        each = (_medium({**p, "permittivity": e}, spec, band) for e in p["permittivity"])
        return em.AnisotropicMedium(**dict(zip(("xx", "yy", "zz"), each)))
    f0 = 0.5 * (band[0] + band[1])
    if "permittivity_table" in p:
        return fit(*_table(p, spec))[0]
    eps = p.get("permittivity", 1.0)
    tan, imag = p.get("loss_tangent", 0.0), p.get("permittivity_imag", 0.0)
    if eps < 1.0:
        index = cmath.sqrt(complex(eps, imag))
        return (em.Drude.from_nk if imag else em.medium_from_nk)(index.real, index.imag, f0)
    sigma = p.get("conductivity", 0.0) + (tan * eps + imag) * 2 * math.pi * f0 * EPS0
    # with "loss": "wideband" the scene builder takes this conductivity for the loss tangent
    # it stands for and holds that over the band (openem.scene.wideband)
    mark = ({"attrs": {ATTRS_KEY: {wideband.TANGENT: tan}}}
            if tan and spec.get("loss") == "wideband" else {})
    mu = p.get("permeability", 1.0)
    lost = p.get("magnetic_loss_tangent", 0.0) * 2 * math.pi * f0 * MU0 * mu
    if "ferrite" in p:
        ferrite, field = p["ferrite"], 1e-6 / MU0                                       # tesla -> A/um
        mu = em.Ferrite(saturation=ferrite["saturation"] * field, bias=[h * field for h in ferrite["field"]],
                        line_width=ferrite.get("line_width", 0.0) * field,
                        frequency=ferrite.get("line_width_at", f0 * 1e-9) * 1e9)
    return em.Medium(permittivity=eps, conductivity=sigma * 1e-6, permeability=mu,      # S/m -> S/um
                     magnetic_conductivity=lost * 1e-6, **mark)                         # ohm/m -> ohm/um


def _loss_tangent_over_the_band(name: str, p: dict, f_lo: float, f_hi: float) -> tuple:
    """``(notes, warnings)`` on a material with a loss tangent in a description that asks for
    losses over the whole band: what holds where, by the rule of
    :mod:`openem.scene.wideband`, which does it."""
    eps, tan = p.get("permittivity", 1.0), p["loss_tangent"]
    f0 = 0.5 * (f_lo + f_hi)
    terms = wideband.constant_loss(f_lo, f_hi)
    share = wideband.held_share(eps, tan, f_lo, f_hi)
    notes, warnings = [], []
    if share < 1.0:
        warnings.append(
            f"{name}: a loss tangent of {tan:g} at a permittivity of {eps:g} cannot be held "
            "over the band in full: the relaxation terms that hold it would take the "
            "permittivity at high frequencies below that of air, which the time step does not "
            f"allow. {100 * share:.0f} % of the loss is held over the band; the rest is a "
            f"conductivity that gives its part at {f0 / 1e9:.4g} GHz, the middle of the band")
    if share > 0.0:
        low, high = wideband.permittivity([f_lo, f_hi], eps, tan, f_lo, f_hi).real
        notes.append(
            f"{name}: the loss tangent {tan:g} holds from {f_lo / 1e9:.4g} to "
            f"{f_hi / 1e9:.4g} GHz, as {len(terms.rates)} relaxation terms whose loss is the "
            f"same at every frequency of the band to within {100 * wideband.TOLERANCE:g} %. A "
            "loss that does not change with the frequency takes a permittivity that falls "
            f"slowly: {eps:g} is the one at {f0 / 1e9:.4g} GHz, the middle of the band, and it "
            f"is {low:.4g} at {f_lo / 1e9:.4g} GHz and {high:.4g} at {f_hi / 1e9:.4g} GHz")
    return notes, warnings


def _geometry(o: dict, k: float):
    from openem import em

    shape = o["shape"]
    if shape == "box":
        lo, hi = bounds(o)
        return em.Box.from_bounds(tuple(lo * k), tuple(hi * k))
    if shape == "sphere":
        return em.Sphere(center=tuple(np.array(o["center"]) * k), radius=o["radius"] * k)
    if shape == "mesh":
        return em.TriangleMesh.from_vertices_faces(np.array(o["vertices"]) * k, o["faces"])
    w = "xyz".index(o["axis"])
    if shape == "cylinder":
        return em.Cylinder(center=tuple(np.array(o["center"]) * k), radius=o["radius"] * k,
                           length=o["length"] * k, axis=w)

    def slab(outline):
        return em.PolySlab(vertices=[tuple(np.array(p) * k) for p in outline], axis=w,
                           slab_bounds=(o["range"][0] * k, o["range"][1] * k))

    shape = slab(o["vertices"])
    for hole in o.get("holes", ()):
        shape = em.ClipOperation(operation="difference", geometry_a=shape, geometry_b=slab(hole))
    return shape


def _port(p: dict, k: float):
    """The port of a normalized description, in um."""
    from openem import rf

    place = {"name": p["name"], "center": tuple(np.array(p["center"]) * k),
             "size": tuple(np.array(p["size"]) * k), "impedance": p["impedance"]}
    if p.get("type") == "wave":
        along = p.get("polarization")
        if isinstance(along, str):
            along = 90.0 * [a for a, size in zip("xyz", p["size"]) if size].index(along)
        return rf.WavePort(direction=p["direction"], mode_index=p.get("mode", 0),
                           near_index=p.get("near_index"), polarization=along,
                           closed=p.get("closed", False), **place)
    return rf.LumpedPort(voltage_axis="xyz".index(p["voltage_axis"]), turn=p.get("turn", 0.0), **place)


def _lumped(e: dict, k: float):
    """The lumped element of a normalized description."""
    from openem import em

    place = {"name": e["name"], "center": tuple(np.array(e["center"]) * k),
             "size": tuple(np.array(e["size"]) * k), "voltage_axis": "xyz".index(e["voltage_axis"])}
    parts = {part: e[part] for part in PARTS if part in e}
    if set(parts) == {"resistance"}:
        return em.LumpedResistor(**parts, **place)
    network = em.RLCNetwork(**parts, network_topology=e.get("connection", "series"))
    return em.LinearLumpedElement(network=network, **place)


def _boundary(name: str, layers: int | None = None):
    """One side of the domain; ``layers`` is the thickness of an absorber in cells, where it is
    not the usual one."""
    from openem import em

    if name == "absorber":                       # an em.Absorber reflects far more of slanted waves
        return em.PML(num_layers=ABSORBER, loss=0.02 / ABSORBER)
    if name == "slow_absorber":
        return em.Absorber()
    if name == "pml" and layers is not None:
        return em.PML(num_layers=layers)
    return {"pml": em.PML, "pec": em.PECBoundary, "pmc": em.PMCBoundary,
            "periodic": em.Periodic}[name]()


#: How deep a "slow_absorber" is, in wavelengths of the background at the lowest frequency. What an Absorber
#: sends back depends on this and not on the number of its cells: of a wave that meets it head on, or at up to
#: 30 degrees, at most 10 % for half a wavelength, 1.3 % for one and 0.004 % for two, and of one at 60 degrees
#: 17 %, 9 % and 2 %, in media of an index from 1 to 3.5 with 20 to 80 cells per wavelength.
ABSORBER_WAVES = 2.0


def _deep_enough(sim, spec: dict, freq: float, notes: list):
    """The simulation with every "slow_absorber" :data:`ABSORBER_WAVES` deep at the frequency ``freq``, as far
    as that leaves the grid within ``mesh.max_cells`` and at most twice as large as with the usual number of
    cells."""
    from openem import em

    index = math.sqrt(max(complex(sim.medium.eps_model(freq)).real, 1e-12))
    usual, wanted = em.Absorber().num_layers, {}
    for a in "xyz":
        steps = np.diff(np.asarray(sim.grid.boundaries.to_dict[a]))
        for side, kind, step in zip(("minus", "plus"), spec["boundaries"][a], (steps[0], steps[-1])):
            if kind == "slow_absorber":
                deep = ABSORBER_WAVES * C0 / freq / index * 1e6
                wanted[a, side] = max(usual, math.ceil(deep / float(step) - 1e-6))
    if not wanted or max(wanted.values()) == usual:
        return sim

    def made(share: float):
        sides = sim.boundary_spec
        for (a, side), n in wanted.items():
            edge = em.Absorber(num_layers=usual + int(share * (n - usual)))
            sides = sides.updated_copy(**{a: getattr(sides, a).updated_copy(**{side: edge})})
        return sim.updated_copy(boundary_spec=sides)

    def cells(s) -> int:
        return math.prod(s.grid.num_cells)

    most = min(2 * cells(sim), max(spec["mesh"]["max_cells"], cells(sim)))
    share, above = (1.0, 1.0) if cells(made(1.0)) <= most else (0.0, 1.0)
    while above - share > 1e-3:
        half = (share + above) / 2
        share, above = (half, above) if cells(made(half)) <= most else (share, half)
    out = made(share)
    each = ", ".join(f"{a}{'-+'[side == 'plus']} {getattr(getattr(out.boundary_spec, a), side).num_layers}"
                     for a, side in wanted)
    notes.append(f"the cells of the \"slow_absorber\": {each}" + (
        f", two wavelengths at {freq / 1e9:.4g} GHz" if share == 1 else
        f". Two wavelengths at {freq / 1e9:.4g} GHz would be {max(wanted.values())} of them, more than the "
        "grid can take: it may send back some of what reaches it"))
    return out


#: The most time steps a description may ask for. The solver keeps several tables with a number per step, of
#: 0.4 GB each at this many, whatever the size of the mesh.
MOST_STEPS = 50_000_000


def _duration(fwidth: float) -> float:
    """How long a Gaussian pulse lasts, in seconds, for the standard deviation
    ``fwidth`` of its spectrum in Hz: its peak comes five standard deviations of its envelope
    after the start, and it has gone as long after the peak."""
    return 10.0 / (2.0 * math.pi * fwidth)


def _turning(s: dict) -> list:
    """The parts of a plane wave of a description that are polarized along a line, with the phase in
    radians of each: the source itself, or two for a wave that turns.

    Two fields ``exp(-i w t)`` along ``u`` and ``v``, where ``u x v`` is the direction of travel, turn from
    ``u`` to ``v``, the right hand, when the second comes a quarter of a period later: with the phase
    ``pi / 2``.
    """
    if s["polarization"] not in TURNS:
        return [(s, 0.0)]
    if not isinstance(s.get("towards", ""), str):
        # the field in the plane of incidence, the one across it and the direction of travel are right-handed
        # for a wave that goes to the high side, where the two axes across it and its own are (_tilt)
        handed = (s["axis"] == "y") == (s["direction"] == "-")
        return [({**s, "polarization": "p"}, 0.0),
                ({**s, "polarization": "s"}, math.pi / 2 if handed == (s["polarization"] == "right")
                 else -math.pi / 2)]
    w = "xyz".index(s["axis"])
    u, v = ("xyz"[(w + 1) % 3], "xyz"[(w + 2) % 3])[::1 if s["direction"] == "+" else -1]
    phase = {u: 0.0, v: math.pi / 2 if s["polarization"] == "right" else -math.pi / 2}
    first, second = (a for a in "xyz" if a != s["axis"])
    if s.get("towards") == second:          # there the field across the plane of incidence points towards
        phase[first] += math.pi             # the low side of the other axis (_tilt)
    return [({**s, "polarization": a}, phase[a]) for a in (u, v)]


def _tilt(s: dict) -> dict:
    """The angles of the plane wave source of a description that arrives at an angle.

    A source tilts the direction of travel from the axis by ``angle_theta`` towards the first of
    the two axes across it (``angle_phi`` 0), the second (a quarter turn) or a way in between, and turns
    the whole direction around for a wave that travels towards the low side; the description counts the
    angle towards the high side of "towards" either way. ``pol_angle`` 0 is the electric field
    in the plane of incidence, a quarter turn the field across it.
    """
    theta = math.radians(s["angle"])
    first = [a for a in "xyz" if a != s["axis"]][0]
    if isinstance(s["towards"], str):
        phi, inside = 0.0 if s["towards"] == first else math.pi / 2, s["towards"]
    else:
        phi, inside = math.radians(s["towards"]), "p"
    return {"angle_theta": theta if s["direction"] == "+" else -theta,
            "angle_phi": phi,
            "pol_angle": 0.0 if s["polarization"] == inside else math.pi / 2,
            # one profile for the band; the solver holds the wave over it itself (openem.oblique)
            "num_freqs": 1}


def _tilted_pulse(s: dict, f_lo: float, f_hi: float, f0: float, spec: dict, notes: list):
    """The pulse of a plane wave at an angle, with a note on the angles over the band.

    Raises:
        SpecError: the band is too wide for the angle.
    """
    from openem import em

    theta = math.radians(s["angle"])
    what = "a beam" if s["type"] == "gaussian_beam" else "a plane wave"
    keeps = ("It keeps its wave vector along the sides of the box" if "box" in s else
             "It keeps its wave vector along the plane that it starts from" if what == "a beam" else
             "The cells keep one phase between them")
    unit = spec["frequency"]["unit"] if "frequency" in spec else "Hz"
    per, grazing = FREQUENCY[unit], oblique.grazing(f0, theta)
    if spec.get("solver") == "fem" and f_lo <= grazing:
        raise SpecError(f"the band is too wide for a plane wave at {abs(s['angle']):g} degrees. {keeps} "
                        f"at every frequency, and up to {grazing / per:.6g} {unit} no wave with it travels: "
                        "narrow the band, or make the angle smaller")
    try:
        width = 0.1 * f0 if spec.get("solver") == "fem" else oblique.pulse_width(f_lo, f_hi, theta)
    except ValueError:
        reach = oblique.EDGE * (f0 - grazing) / oblique.REACH
        raise SpecError(
            f"the band is too wide for {what} at {abs(s['angle']):g} degrees. {keeps} "
            "at every frequency, so the wave is steeper at lower "
            f"frequencies and runs along the surface at {grazing / per:.6g} "
            f"{unit}. Around the middle of this band, {f0 / per:.6g} {unit}, one run covers "
            f"{(f0 - reach) / per:.6g} to {(f0 + reach) / per:.6g} {unit} at most: narrow the "
            "band, or make the angle smaller") from None
    if f_hi > f_lo:
        low, high = (math.degrees(float(oblique.angle(f, f0, theta))) for f in (f_lo, f_hi))
        notes.append(
            f"{what[2:]}: {s['angle']:g} degrees from {s['axis']} at {f0 / 1e9:.6g} GHz, the "
            f"middle of the band. {keeps}, so the angle changes "
            f"with the frequency: {low:.4g} degrees at {f_lo / 1e9:.6g} GHz and {high:.4g} "
            f"degrees at {f_hi / 1e9:.6g} GHz")
    return em.GaussianPulse(freq0=f0, fwidth=width)


def _beam_source(s: dict, k: float, pulse):
    """The beam ``s`` of a description as a source, with ``k`` um to its unit of length."""
    from openem import em

    w = "xyz".index(s["axis"])
    plane = tuple(0 if d == w else em.inf for d in range(3))
    # the source counts the two directions across the beam from the one it is tilted towards; without an
    # angle that is any, and here the one in which the beam may have a width
    towards = s.get("towards", next(a for a in "xyz" if a not in (s["axis"], s.get("uniform"))))
    tilt = _tilt({**s, "angle": s.get("angle", 0.0), "towards": towards})
    del tilt["num_freqs"]
    ahead = s["focus"] * k * (-1 if s["direction"] == "+" else 1)        # counted towards the low side
    wide = s["waist"] * k
    return em.AstigmaticGaussianBeam(
        center=tuple(x * k for x in s["center"]), size=plane, source_time=pulse, direction=s["direction"],
        waist_sizes=(wide, UNIFORM * wide if "uniform" in s else wide), waist_distances=(ahead, ahead),
        **tilt)


def _beam_advice(s: dict, source, sim, spec: dict, d_lo, d_hi, f_lo: float) -> list:
    """What to tell about the beam ``s``, whose source is ``source``: a waist too narrow for its formula, and
    sides of the domain that cut it where it starts.

    Raises:
        SpecError: its plane lies outside the domain, or its waist is below half a wavelength.
    """
    from openem.scene.modes import _medium_at

    w, unit, out = "xyz".index(s["axis"]), spec["unit"], []
    at = np.array(s["center"])
    if not d_lo[w] < at[w] < d_hi[w] or np.any(at < d_lo) or np.any(at > d_hi):
        raise SpecError(f"the beam starts at {at.tolist()}, and the domain is "
                        f"[{d_lo.tolist()} .. {d_hi.tolist()}]")
    k = LENGTH[unit]
    index = math.sqrt(max(complex(_medium_at(sim, source.center).eps_model(f_lo)).real, 1e-12))
    length = C0 / f_lo / index / (k * 1e-6)
    if s["waist"] < 0.5 * length:
        raise SpecError(f"a beam with a waist of {s['waist']:g} {unit} is narrower than half of the longest "
                        f"wavelength where it starts ({length:.4g} {unit}), and no such beam exists")
    if s["waist"] < length:
        out.append(f"beam: its waist of {s['waist']:g} {unit} is below the longest wavelength where it "
                   f"starts ({length:.4g} {unit}). The field that is sent out is that of a wide beam, so "
                   "further on it is not quite the beam of that formula")
    reach = math.pi * s["waist"] ** 2 / length                     # of the narrow part, the Rayleigh length
    spot = s["waist"] * math.hypot(1.0, s["focus"] / reach)
    lost = 0.0
    for d, a in enumerate("xyz"):
        if d == w or a == s.get("uniform"):
            continue
        wide = spot / math.cos(math.radians(s["angle"])) if a == s.get("towards") else spot
        for side, room in enumerate((at[d] - d_lo[d], d_hi[d] - at[d])):
            # a wall through its middle leaves one half of it
            if room > 1e-9 * wide or spec["boundaries"][a][side] in OPEN:
                lost += 0.5 * math.erfc(math.sqrt(2) * room / wide)
    if lost > BEAM_CUT:
        out.append(f"beam: where it starts its field falls to 1/e at {spot:.4g} {unit} from its middle, and "
                   f"{lost:.2g} of its power lies beyond the sides of the domain. Give the domain twice that "
                   "distance on every side of the beam")
    return out


def _slowest(media, freq: float) -> float:
    """The largest group index of ``media`` at ``freq``, 1 or more: how much longer than in vacuum a pulse
    takes. Films have no inside. Metals and media at a resonance are left out: no wave gets ten wavelengths
    far in them."""
    from openem import em

    out, near = [1.0], (0.99 * freq, freq, 1.01 * freq)
    for m in media:
        if isinstance(m, em.Medium2D):
            continue
        before, at, after = (np.array(m.eps_diagonal(f)) * np.array(m.mu_diagonal(f)) for f in near)
        clear = (at.real > 0) & (np.abs(at.imag) < 0.1 * at.real)
        out += [*((near[2] * np.sqrt(np.abs(after.real)) - near[0] * np.sqrt(np.abs(before.real)))[clear]
                  / (near[2] - near[0]))]
    return float(max(out))


def _absorber_layers(tilted: dict | None, axis: str, f_lo: float, f0: float,
                     notes: list) -> int | None:
    """The thickness in cells of the absorbers along ``axis`` for a plane wave at an angle that
    travels along it, or None for the usual number."""
    if tilted is None or tilted["axis"] != axis:
        return None
    steepest = float(oblique.angle(f_lo, f0, math.radians(tilted["angle"])))
    layers = max(12, math.ceil(PML_PER_COSINE / math.cos(steepest)))
    if layers > 12:
        notes.append(f"absorbers: {layers} cells thick along {axis} instead of 12, for a wave "
                     f"that meets them at up to {math.degrees(abs(steepest)):.3g} degrees")
    return layers


def _order_starts(cell: dict, index: float, f_from: float, f_to: float) -> list:
    """The diffraction orders of a cell with periodic sides that start to travel between two
    frequencies: ``[(frequency in Hz, order)]`` by frequency, an order being one number per
    periodic axis. Below that frequency the order dies away from the structure, above it the
    order travels, and at it the order runs along the faces of the cell.

    Args:
        cell: ``{axis: (phase between two neighbouring cells along it in turns, length of the
            cell along it in metres)}`` for every axis with periodic sides.
        index: Refractive index of the background.
    """
    axes = sorted(cell)
    most = [int(f_to * index * cell[a][1] / C0) + 2 for a in axes]
    found = []
    for order in itertools.product(*[range(-n, n + 1) for n in most]):
        f = C0 / index * math.sqrt(sum(((cell[a][0] + n) / cell[a][1]) ** 2
                                        for a, n in zip(axes, order)))
        if f > 0.0 and f_from <= f <= f_to:
            found.append((f, order))
    return sorted(found)


def _order_warning(starts: list, axes: list, called, fem: bool = False) -> str:
    """The warning for the orders of :func:`_order_starts`, one frequency named once;
    ``called(f)`` is what a frequency is called in the description."""
    named = {}
    for f, order in starts:
        named.setdefault(called(f), order)
    shown = [f"{f} (order {', '.join(f'{n:d} along {a}' for a, n in zip(axes, order))})"
             for f, order in list(named.items())[:3]]
    more = len(named) - len(shown)
    return ("boundaries: " + ("diffraction orders start" if len(named) > 1
                              else "a diffraction order starts")
            + " to travel at " + " and at ".join(shown)
            + (f" and at {more} more frequencies" if more else "")
            + (", in the band" if fem else ", in the band or next to it")
            + ". At such a frequency the wave of the order runs along the absorber, which does not take it "
            "up: "
            + ("" if fem else "the run takes long to die away, and ")
            + "the curves next to that frequency are not to be trusted. Leave half a wavelength of air or "
            "more between the structure and the absorber")


def _goes_on(p: dict) -> bool:
    """Whether the guide of a port goes on behind it, out of the domain."""
    return p.get("type") == "wave" and not p.get("closed")


def _feeds(spec: dict, boxes: list, d_lo, d_hi) -> dict:
    """The sides of the domain where guides of wave ports leave it, ``{(axis, side): (at, ports)}``: where
    a closed box around the structure meets these guides, and the corners of their ports.

    ``boxes`` are the corners of the objects, as they are continued behind the ports, and of everything else
    but these ports. The box lies behind whatever ends inside the domain, and not in front of a port, since
    a guide and the horn at its end may be one object. What leaves the domain there without being a part of
    a guide would carry power away, so such a side is left out.
    """
    out: dict = {}
    for p in spec["ports"]:
        if _goes_on(p):
            d, c, s = p["size"].index(0.0), np.array(p["center"]), np.array(p["size"]) / 2
            out.setdefault((d, 0 if p["direction"] == "+" else 1), []).append((c - s, c + s))
    found = {}
    for (d, side), ports in out.items():
        sign, end = (-1.0, 1.0)[side], (d_lo, d_hi)[side][d]
        across = [a for a in range(3) if a != d]
        leaving = [b for b in boxes if sign * (b[side][d] - end) >= 0]
        if not all(any(np.all(b[0][across] <= hi[across]) and np.all(b[1][across] >= lo[across])
                       for lo, hi in ports) for b in leaving):
            continue
        planes = max(sign * lo[d] for lo, _ in ports)
        inside = max((sign * b[side][d] for b in boxes if sign * (b[side][d] - end) < 0), default=-math.inf)
        found[d, side] = (sign * (planes if inside <= planes else 0.5 * (inside + sign * end)), ports)
    return found


def _incident_box(wave: dict, spec: dict, boxes: list, d_lo, d_hi) -> tuple:
    """Where the plane wave ``wave`` of a scatterer lies: the corners of its box (infinite along a
    periodic axis) and those of what the box has to hold.

    ``boxes`` are the corners of the objects. One that reaches through the whole domain on the open axes
    across the wave, such as the substrate under a particle, is a layer that the wave passes as well:
    the box cuts it at the sides, and only its faces across the wave have to lie in the box. Around the rest
    the box keeps a third of the room there is up to the absorber ("auto"); with nothing but layers it
    takes the middle third of the domain across the wave.
    """
    w = "xyz".index(wave["axis"])
    endless = np.array([spec["boundaries"][a][0] == "periodic" for a in "xyz"])
    open_across = [d for d in range(3) if d != w and not endless[d]]
    layers = [all(lo[d] <= d_lo[d] and hi[d] >= d_hi[d] for d in open_across) for lo, hi in boxes]
    for o, layer in zip(spec["objects"], layers):
        if layer and open_across and by_axis(properties(o["material"], spec)):
            raise SpecError(f"sources[0].box: the wave passes the layer {o.get('name', 'of an object')!r}, "
                            "whose permittivity is not the same in all directions")
    bodies = [b for b, layer in zip(boxes, layers) if not layer] or boxes
    low, high = np.min([b[0] for b in bodies], axis=0), np.max([b[1] for b in bodies], axis=0)
    faces = [x for lo, hi in boxes for x in (lo[w], hi[w]) if d_lo[w] < x < d_hi[w]]
    if all(layers):                                # nothing but layers: the box is in the middle of them
        low, high = 0.5 * (d_lo + d_hi), 0.5 * (d_lo + d_hi)
        low[w], high[w] = min(faces, default=low[w]), max(faces, default=high[w])
    low[w], high[w] = min([low[w], *faces]), max([high[w], *faces])
    unit = spec["unit"]
    for d, a in enumerate("xyz"):
        if not endless[d] and not d_lo[d] < low[d] <= high[d] < d_hi[d]:
            raise SpecError(
                f"sources[0].box: the objects reach from {low[d]:g} to {high[d]:g} {unit} along {a}, and the "
                f"domain from {d_lo[d]:g} to {d_hi[d]:g}. A plane wave in a box needs air on every side of "
                "what scatters it; a layer that the wave passes has to go through the whole domain on the "
                "axes across the wave")
    if wave["box"] == "auto":
        box_lo, box_hi = low - (low - d_lo) / 3, high + (d_hi - high) / 3
    else:
        c, s = np.array(wave["box"]["center"]), np.array(wave["box"]["size"])
        box_lo, box_hi = c - s / 2, c + s / 2
        for d, a in enumerate("xyz"):
            if not endless[d] and not d_lo[d] < box_lo[d] < low[d] <= high[d] < box_hi[d] < d_hi[d]:
                raise SpecError(
                    f"sources[0].box goes from {box_lo[d]:g} to {box_hi[d]:g} {unit} along {a}. It has to "
                    f"hold the objects, which reach from {low[d]:g} to {high[d]:g}, and to lie in the "
                    f"domain, from {d_lo[d]:g} to {d_hi[d]:g}, with room on both sides of its faces")
    box_lo, box_hi = np.where(endless, -np.inf, box_lo), np.where(endless, np.inf, box_hi)
    return box_lo, box_hi, low, high


def _entered(wave: dict, held: tuple, spec: dict, boxes: list, d_lo, d_hi):
    """The name or the properties of the material in which the plane wave ``wave`` enters its box, whose
    corners are the first two of ``held``: that of the last layer there, or the background."""
    w = "xyz".index(wave["axis"])
    at = held[0 if wave["direction"] == "+" else 1][w]
    across = [d for d in range(3) if d != w]
    out = spec["background"]
    for o, (lo, hi) in zip(spec["objects"], boxes):
        if lo[w] < at < hi[w] and all(lo[d] <= d_lo[d] and hi[d] >= d_hi[d] for d in across):
            out = o["material"]
    return out


def _check_incident_box(held: tuple, lines: list, k: float) -> None:
    """Raise where the grid ``lines`` (um) leave too few cells beside a face of the box of a plane wave: one
    to keep the objects off it, and three more for the faces that record the far field."""
    box_lo, box_hi, low, high = (np.asarray(x) * k for x in held)
    for d, a in enumerate("xyz"):
        for face, body, end in ((box_lo[d], low[d], lines[d][0]),
                                (box_hi[d], high[d], lines[d][-1])):
            if not np.isfinite(face):
                continue
            at = lines[d][np.argmin(np.abs(lines[d] - face))]           # where the solver puts the face
            inside = np.count_nonzero((lines[d] > min(at, body)) & (lines[d] < max(at, body)))
            outside = np.count_nonzero((lines[d] > min(at, end)) & (lines[d] < max(at, end)))
            if inside < 1 or outside < 3 or (at - body) * (face - body) <= 0:
                raise SpecError(
                    f"sources[0].box: along {a} the grid has {inside} lines between the objects and the "
                    f"face of the box at {at / k:g}, and {outside} from there to the absorber; it takes 1 "
                    "and 3. Give the domain more padding, or the mesh more cells per wavelength")


def _endless(spec: dict, boxes: list, d_lo, d_hi, towards: str | None = None) -> tuple | None:
    """The layers without end among the objects: ``(axis across them, their indices in the order they
    are placed)``, or None.

    A layer is a box that goes beyond the domain on both sides of the two axes along it, where the absorber
    goes on with it, or up to a conducting wall there. ``boxes`` are the corners of the objects; ``towards``
    names the axis, by default the first one that has such a layer, from z to x.
    """
    def leaves(i: int, d: int) -> bool:
        low, high = spec["boundaries"]["xyz"[d]]
        lo, hi = boxes[i]
        return ((lo[d] <= d_lo[d] if low in ("pec", "pmc") else low in OPEN and lo[d] < d_lo[d])
                and (hi[d] >= d_hi[d] if high in ("pec", "pmc") else high in OPEN and hi[d] > d_hi[d]))

    flat = [i for i in placing_order(spec) if spec["objects"][i]["shape"] == "box"]
    for w in ("xyz".index(towards),) if towards else (2, 1, 0):
        found = [i for i in flat if all(leaves(i, d) for d in range(3) if d != w)]
        if found and set(OPEN) & set(spec["boundaries"]["xyz"[w]]):
            return w, found
    return None


def _stack(spec: dict, axis: int, layers: list, boxes: list, d_lo, d_hi) -> tuple[list, list]:
    """``(surfaces, materials)`` along ``axis`` from the low end to the high end, for layers from
    :func:`_endless`: the positions, in the unit of the description, and the material between them, one more
    than positions. A layer that leaves the domain fills the half space; a conducting wall is one too."""
    parts = [(-math.inf, math.inf, spec["background"])]
    for i in layers:
        lo, hi = float(boxes[i][0][axis]), float(boxes[i][1][axis])
        lo, hi = (-math.inf if lo < d_lo[axis] else lo), (math.inf if hi > d_hi[axis] else hi)
        cut = []
        for a, b, material in parts:
            if a == b and (a <= lo or a >= hi):
                cut.append((a, b, material))                       # a sheet beside the new layer
            cut += [(x, y, material) for x, y in ((a, min(b, lo)), (max(a, hi), b)) if x < y]
        parts = sorted([*cut, (lo, hi, spec["objects"][i]["material"])], key=lambda part: part[:2])
    low, high = spec["boundaries"]["xyz"[axis]]
    if low not in OPEN:
        parts = [(-math.inf, d_lo[axis], "pec"), *((max(a, d_lo[axis]), b, m) for a, b, m in parts
                                                   if b > d_lo[axis])]
    if high not in OPEN:
        parts = [*((a, min(b, d_hi[axis]), m) for a, b, m in parts if a < d_hi[axis]),
                 (d_hi[axis], math.inf, "pec")]
    return [a for a, _, _ in parts[1:]], [m for _, _, m in parts]


def _permittivity(material, spec: dict, band: tuple, freq: float) -> complex | None:
    """The relative permittivity of a layer at ``freq`` (Hz) for ``exp(-i w t)``; None for a metal."""
    p = properties(material, spec)
    if p.get("pec") or (is_metal(material, spec) and not solved_inside(material, spec)):
        return None
    if "sheet_resistance" in p or p.get("permeability", 1.0) != 1.0 or p.get("ferrite") or by_axis(p):
        raise SpecError(f"a far_field monitor over a layer without end of {material_label(material)}: it "
                        "takes dielectrics that are the same in all directions and metals, without a "
                        "permeability, and no resistive films")
    medium = _medium({**p, "loss_tangent": 0.0} if spec.get("loss") == "wideband" else p, spec, band)
    tangent = p.get("loss_tangent", 0.0) if spec.get("loss") == "wideband" else 0.0
    return complex(medium.eps_model(freq)) + 1j * tangent * p.get("permittivity", 1.0)


def _beside_layers(endless: tuple, surfaces: list, boxes: list, d_lo, d_hi) -> tuple:
    """The corners of what the box of a far field holds among the layers ``endless`` (:func:`_endless`):
    everything else, and the ``surfaces`` of the layers inside the domain."""
    axis, layers = endless
    rest = [b for i, b in enumerate(boxes) if i not in layers]
    low = np.min([lo for lo, _ in rest], axis=0) if rest else 0.5 * (d_lo + d_hi)
    high = np.max([hi for _, hi in rest], axis=0) if rest else 0.5 * (d_lo + d_hi)
    inside = [z for z in surfaces if d_lo[axis] < z < d_hi[axis]]
    low[axis], high[axis] = min([low[axis], *inside]), max([high[axis], *inside])
    return low, high


def _over_layers(name: str, axis: int, surfaces: list, stack: list, record: dict, spec: dict, band: tuple,
                 k: float, notes: list, warnings: list) -> dict:
    """What the record of a ``far_field`` monitor has more with layers without end across ``axis``
    (:func:`_stack`): ``layers``, with the ``axis``, the ``edges`` in um and the ``permittivity`` of every
    medium at every frequency as :func:`openem.farfield.over_layers` takes them. A conducting wall on the
    axis is one of the layers and no longer one of the ``walls``."""
    if any(d == axis and kind != "pec" for d, _, kind in record["walls"]):
        raise SpecError(f"monitor {name!r}: layers without end on a \"pmc\" wall are not supported")
    media = [[_permittivity(m, spec, band, f) for m in stack] for f in record["freqs"]]
    clear = [e is not None and e.imag <= 1e-9 * abs(e) for e in (media[0][0], media[0][-1])]
    if not any(clear):
        raise SpecError(f"monitor {name!r}: the media on both sides of the layers absorb or conduct, so "
                        "nothing gets far away")
    labels = [material_label(m) for m in stack]
    text = (f"monitor {name!r}: {' / '.join(labels)} along {'xyz'[axis]}, from the low side to the high "
            "side, go on without end beyond the domain. The far field is that on the "
            + " and the ".join(side for side, ok in zip(("low", "high"), clear) if ok) + " side")
    most = max(e.real for e, ok in zip((media[0][0], media[0][-1]), clear) if ok)
    notes.append(text)
    if any(e is not None and e.real > most * (1 + 1e-9) for e in media[0][1:-1]):
        warnings.append(f"monitor {name!r}: a layer is denser than the media on both sides, so a part of the "
                        "power can run along the layers, guided by them. It is not in the pattern, the "
                        "radiated power and the radiation efficiency")
    return {"layers": {"axis": axis, "edges": [float(z) * k for z in surfaces], "permittivity": media},
            "walls": [w for w in record["walls"] if w[0] != axis]}


def far_field_box(name: str, freqs, spec: dict, parts_lo, parts_hi, d_lo, d_hi, k: float,
                  lib=None, feeds=None):
    """The box of a ``far_field`` monitor and the plane monitors on its faces.

    On an open side the face lies half way between the objects and the absorber. A conducting
    wall is a mirror: there is no face on it, the box reaches it, and the far field is completed
    with the images (:func:`openem.farfield.mirror`). The guide of a wave port goes through the face
    on its side, and the field in it does not count.

    Args:
        name: Name of the monitor.
        freqs: Its frequencies in Hz.
        spec: Read for ``spec["boundaries"]`` only: per axis the kinds of the low and the high
            side (one of :data:`BOUNDARIES`).
        parts_lo, parts_hi: Corners of the box that holds all objects, ports and dipoles. On a side
            with ``feeds``, where the face goes through.
        d_lo, d_hi: Corners of the domain.
        k: Micrometres per unit of length of the corners.
        lib: The module whose ``FieldMonitor`` is made, by default :mod:`openem.em`.
        feeds: The sides where guides leave, from :func:`_feeds`.

    Returns:
        ``(record, monitors)``. The record holds ``name``, ``freqs`` (Hz), ``low`` and ``high``
        (the box, um), ``origin`` (um), ``faces`` as ``[axis, sign, monitor name]``,
        ``walls`` as ``[axis, side, kind]`` and ``guides`` as ``[monitor name, [low, high], [low, high]]``.
        With ``whole`` the walls are planes of symmetry (:func:`openem.farfield.mirror`).
    """
    if lib is None:
        from openem import em as lib

    from openem import farfield

    low, high, origin = np.zeros(3), np.zeros(3), 0.5 * (parts_lo + parts_hi)
    walls, open_sides, guides, feeds = [], [], [], feeds or {}
    tol = 1e-9 * float(np.max(d_hi - d_lo))
    for d, a in enumerate("xyz"):
        kinds = spec["boundaries"][a]
        if "periodic" in kinds:
            raise SpecError(f"monitor {name!r}: the far field of a periodic structure is not "
                            "available; a far_field monitor needs open space or conducting "
                            f"walls, and the {a} boundaries are periodic")
        if all(kind in ("pec", "pmc") for kind in kinds):
            raise SpecError(f"monitor {name!r}: there are conducting walls on both sides along "
                            f"{a}, so nothing radiates into open space that way")
        for side, kind in enumerate(kinds):
            target = (low, high)[side]
            if kind in ("pec", "pmc"):
                target[d] = (d_lo, d_hi)[side][d]
                origin[d] = target[d]
                walls.append([d, -1 if side == 0 else 1, kind])
                continue
            if (d, side) in feeds:
                target[d], ports = feeds[d, side]
                guides += [(d, -1 if side == 0 else 1, lo * k, hi * k) for lo, hi in ports]
                open_sides.append((d, -1 if side == 0 else 1))
                continue
            gap = (parts_lo[d] - d_lo[d]) if side == 0 else (d_hi[d] - parts_hi[d])
            if not gap > tol:
                raise SpecError(
                    f"monitor {name!r}: there is no air between the objects and the absorber on "
                    f"the {('low', 'high')[side]} {a} side. A far_field monitor needs every "
                    "object to end inside the domain: use a board of finite size and a padding "
                    "of air around it. Only the guide of a wave port may leave, on the side of its port")
            target[d] = (parts_lo[d] - 0.5 * gap) if side == 0 else (parts_hi[d] + 0.5 * gap)
            open_sides.append((d, -1 if side == 0 else 1))
    faces, monitors = [], []
    centre, size = 0.5 * (low + high), high - low
    for d, sign in open_sides:
        c, s = centre.copy(), size.copy()
        c[d] = low[d] if sign < 0 else high[d]
        s[d] = 0.0
        mon = f"{name}__far_{'xyz'[d]}{'m' if sign < 0 else 'p'}"
        monitors.append(lib.FieldMonitor(center=tuple(c * k), size=tuple(s * k),
                                        freqs=[float(f) for f in freqs], name=mon))
        faces.append([d, sign, mon])
    record = {"name": name, "freqs": [float(f) for f in freqs], "low": (low * k).tolist(),
              "high": (high * k).tolist(), "origin": (origin * k).tolist(), "faces": faces,
              "walls": walls, "guides": farfield.sections(faces, guides)}
    return record, farfield.at_their_places(monitors, record["guides"])


#: A strip over a ground plane keeps its impedance within about 2 % when the cells next to it
#: are no thicker than this fraction of its width (5 % low at a third, 10 % low at two thirds);
#: thicker than ADVISE of the width, the description gets a warning.
STRIP_CELL = 1.0 / 6.0
STRIP_ADVISE = 1.0 / 4.0
STRIP_CELLS_ACROSS = 3
#: A strip is over a ground plane when the conductor it faces is no farther away than this many
#: strip widths. Farther off (a probe in a waveguide, an element of an array of dipoles) it is a
#: wire in open space, and the rule above does not apply.
STRIP_REACH = 4.0
#: A strip far from any conductor acts wider than drawn when the cells next to its plane are thick: a strip
#: dipole then resonates 0.1 % low at half its width, 0.3 % at once, 0.7 % at twice and 1.2 % at three and a
#: half times. So the cells there are at most WIRE_CELL widths, on a fine mesh as on a coarse one, unless the
#: description has a max_step for a strip of that plane or the grid would have too many cells. These two are
#: told beyond WIRE_BESIDE widths. Conductors count up to STRIP_REACH widths away, above, below and beside it.
WIRE_BESIDE = 1.5
WIRE_CELL = 0.5
#: Two free edges of metal sheets that lie closer together than the cells allow (the edge of a
#: line above the edge of an opening in its ground plane) each keep a grid line on themselves.
#: The description then gets a warning that asks for cells small enough to hold both, unless the
#: two are closer than this part of the cells there: such a pair was probably meant to end in one
#: place, and cells that many times smaller are not asked for.
EDGE_APART = 1.0 / 8.0
#: The grid follows a round wall in steps. For waves whose currents run around it, such as TE11, a
#: cylindrical cavity in metal then acts as if its wall were this many cells farther out (the cut-off
#: of a round guide with 12 to 48 cells across it), so its resonances come out low by twice this over
#: the number of cells across the diameter. For currents along the cylinder, as of TM010, the wall is
#: where it is drawn to a tenth of a cell. Above ROUND_ADVISE the description gets a warning.
ROUND_WALL = 0.3
ROUND_ADVISE = 0.01


def _ask(asks: dict, cells: dict) -> str:
    """The sentence that says to give objects these least numbers of cells, which ``asks`` gets too."""
    have = asks.setdefault("min_cells", {})
    for name, three in cells.items():
        have[name] = [max(a, b) for a, b in zip(three, have.get(name, three))]
    return f" Set mesh.min_cells to {json.dumps(cells)}."


def _unheld(gap: dict) -> bool:
    """Whether the cells normal to the sheets are too thick for a gap, an entry of ``meshing.gaps_of``."""
    return gap["limited"] or (gap["asked"] is not None and gap["asked"] > gap["cells"])


def _gap_advice(gaps: list, unit: str, k: float, asks: dict) -> list:
    """What the grid could not do for the gaps between conducting sheets of one plane, as
    sentences that say what to change. ``gaps`` comes from ``meshing.gaps_of``, and ``asks`` gets the
    numbers of the sentences, see ``Built.mesh_asks``. A gap that is ``told`` gets its cells from the
    sentence on a strip of its plane, see :func:`_wire_advice`."""
    out = []
    for gap in gaps:
        short = gap["asked"] is not None and gap["asked"] > gap["cells"]
        if not _unheld(gap) or gap.get("told"):
            continue
        a, b = gap["between"]
        axis = "xyz"[gap["normal_axis"]]
        thick = f"{gap['normal'] / k:.3g} {unit} thick along {axis}"
        if short:
            text = (f"mesh: gap_cells asks for {gap['asked']} cells across the gap between "
                    f"{a!r} and {b!r} ({gap['width'] / k:.4g} {unit}); the grid makes "
                    f"{gap['cells']}, because the cells beside the plane of the two are {thick} "
                    "and thinner cells across the gap could not hold its edges.")
        else:
            text = (f"mesh: the gap between {a!r} and {b!r} is {gap['width'] / k:.4g} {unit} "
                    f"wide and the cells beside the plane of the two are {thick}. Cells that "
                    "thick cannot hold the edges of a gap that narrow: the two conductors act "
                    "wider than drawn and the coupling across the gap comes out too strong.")
        if gap["layer"]:
            cells = [0, 0, 0]
            cells[gap["normal_axis"]] = gap["layer"][1]
            text += _ask(asks, {gap["layer"][0]: cells})
        out.append(text)
    return out


def _edge_advice(spec: dict, crowded: list, k: float, box: tuple, told, gaps: list, asks: dict) -> list:
    """What the grid lacks where two free edges of metal sheets lie close together, as sentences
    that say what to change: per axis one for the pairs that smaller cells can hold and one for
    the pairs that are closer than :data:`EDGE_APART` of the cells there.

    Args:
        crowded: The pairs of edges that keep a grid line on themselves, from
            ``meshing.crowded_edges_of``.
        box: The two corners of the domain, in micrometres.
        told: Names of strips that have been told to take more cells across already; the pair
            that the two edges of such a strip make is left out.
        gaps: What the grid did with the gaps, from ``meshing.gaps_of``. An edge of a gap takes
            its cells from the gap, so it asks for more cells across the gap.
        asks: Gets the numbers of the sentences, see ``Built.mesh_asks``.
    """
    unit = spec["unit"]
    named = []                                      # the part of each named object in the domain
    for o in spec["objects"]:
        if o.get("name"):
            lo, hi = bounds(o)
            named.append((o["name"], np.maximum(lo, np.asarray(box[0]) / k),
                          np.minimum(hi, np.asarray(box[1]) / k)))
    known = {name for name, _, _ in named}
    now = spec["mesh"]["min_cells"]

    def said(c: dict, more: int, axis: int) -> str:
        gap, a, b = (c["at"][1] - c["at"][0]) / k, c["names"][0][0], c["names"][1][0]
        a_, b_ = (repr(n) if n in known else "a metal sheet" for n in (a, b))
        who = f"the two edges of {a_}" if a == b else f"an edge of {a_} and an edge of {b_}"
        also = (f" (and {more} more pair{'s' if more != 1 else ''} of edges along "
                f"{'xyz'[axis]})") if more else ""
        return f"mesh: {who} are {gap:.4g} {unit} apart along {'xyz'[axis]}{also}"

    out = []
    for axis in range(3):
        pairs = [c for c in crowded if c["axis"] == axis and c["room"] > 0
                 and not (set(c["names"][0]) & set(c["names"][1]) & set(told))]
        pairs.sort(key=lambda c: (c["at"][1] - c["at"][0], c["at"]))
        near = [c for c in pairs if c["room"] < EDGE_APART * c["step"]]
        rest = [c for c in pairs if c["room"] >= EDGE_APART * c["step"]]
        if rest:
            asked, across, between = {}, 0, None
            for c in rest:
                low, high, room = c["at"][0] / k, c["at"][1] / k, c["room"] / k
                slack = 1e-9 * max(abs(low), abs(high), high - low)

                def cells(extent: float) -> int:
                    return int(np.ceil(extent / room - 1e-9))

                # cells that small are asked of the smallest named object that holds both edges,
                # or of a sheet that ends at each of them, whichever takes fewer cells
                holds = [(cells(float(hi[axis] - lo[axis])), name) for name, lo, hi in named
                         if lo[axis] <= low + slack and hi[axis] >= high - slack]
                ends = []
                for names in c["names"]:
                    own = [(cells(float(hi[axis] - lo[axis])), name) for name, lo, hi in named
                           if name in names]
                    ends += [min(own)] if own else []
                takers = [min(holds)] if holds else []
                if len(ends) == 2 and (not takers or sum(n for n, _ in ends) < takers[0][0]):
                    takers = ends
                for n, name in takers:
                    asked[name] = max(asked.get(name, 0), n)
                # an edge of a gap takes its cell from the gap: that many cells across the gap
                for at, held in zip(c["at"], c["held"]):
                    for g in gaps if held else ():
                        ends_ = (g["lo"][g["axis"]], g["hi"][g["axis"]])
                        if g["axis"] == axis and min(abs(at - e) for e in ends_) <= slack * k:
                            across = max(across, cells(g["width"] / k))
                            between = between or g["between"]
            c = rest[0]
            text = (f"{said(c, len(rest) - 1, axis)} and the cells there are "
                    f"{c['step'] / k:.4g} {unit}. Cells that large cannot hold two edges that "
                    "close where they act as drawn: each edge gets a grid line on itself and "
                    f"the conductors act larger than they are. Cells of {c['room'] / k:.3g} "
                    f"{unit} or smaller hold both.")
            if across and not (isinstance(spec["mesh"]["gap_cells"], int)
                               and spec["mesh"]["gap_cells"] >= across):
                text += (" The gap between {!r} and {!r} has cells of its own and takes {} of "
                         "that size. Set mesh.gap_cells to {}.").format(*between, across, across)
                asks["gap_cells"] = max(asks.get("gap_cells", 0), across)
            if asked:
                # the whole entry of each object, with what the description asks of it already
                entry = {}
                for name, n in asked.items():
                    entry[name] = [int(v) for v in now.get(name, [0, 0, 0])]
                    entry[name][axis] = max(entry[name][axis], n)
                text += _ask(asks, entry)
            out.append(text)
        if near:
            c = near[0]
            out.append(f"{said(c, len(near) - 1, axis)}, a small part of the cells there "
                       f"({c['step'] / k:.4g} {unit}). As drawn, each edge gets a grid line on "
                       "itself and the conductors act larger than they are. If the two are "
                       "meant to end in one place, draw them there; cells that hold both "
                       f"would have to be {c['room'] / k:.3g} {unit} or smaller.")
    return out


def _metal_sheets(spec: dict) -> list:
    """The boxes of metal without a thickness: object, normal axis, position, low corner and high corner."""
    out = []
    for o in spec["objects"]:
        if o["shape"] == "box" and is_metal(o["material"], spec):
            lo, hi = bounds(o)
            flat = [d for d in range(3) if hi[d] - lo[d] == 0]
            if len(flat) == 1:
                out.append((o, flat[0], float(lo[flat[0]]), lo, hi))
    return out


def _metal_faces(spec: dict) -> list:
    """The objects of metal that have flat faces: object, the axes across which these lie, low corner and high
    corner. A sheet has them across its normal, a box across all axes, an upright cylinder and a polygon
    across their own axis."""
    out = []
    for o in spec["objects"]:
        lo, hi = bounds(o)
        if is_metal(o["material"], spec) and np.sum(hi == lo) <= 1:
            n = sheet_axis(o)
            if axes := [d for d in range(3) if _flat_faces(o, d)] if n is None else [n]:
                out.append((o, axes, lo, hi))
    return out


def _strip_and_ground(spec: dict, metals: list, lo, hi, n: int, pos: float, lines: list, k: float) -> tuple:
    """Of the sheet from ``lo`` to ``hi`` across the axis ``n`` at ``pos``: the axis of its width, the width,
    and where the nearest conductor lies that it faces, infinity where there is none.

    That is a conducting wall, or a flat face of one of ``metals`` (from :func:`_metal_faces`) that reaches
    over the whole width of the sheet: a ground plane or a block, not a probe or a narrower strip beside it.
    What is not a box has to do so where the two share the middle of their length. Not seen are spheres,
    meshes and cylinders that lie, whose distance is not the same over the width, and the walls of a hollow
    in a metal. ``lines``: the grid lines along x, y and z, in micrometres."""
    d_w, d_l = sorted((d for d in range(3) if d != n), key=lambda d: hi[d] - lo[d])
    width, facing = float(hi[d_w] - lo[d_w]), []
    for o, axes, lo2, hi2 in metals:
        if not (n in axes and (lo2[n] > pos or hi2[n] < pos) and lo2[d_w] <= lo[d_w] and hi2[d_w] >= hi[d_w]
                and all(lo2[d] < hi[d] and hi2[d] > lo[d] for d in (d_w, d_l))):
            continue
        if o["shape"] != "box":
            at = np.tile((lo2 + hi2) / 2, (3, 1))
            at[:, d_l] = (max(lo[d_l], lo2[d_l]) + min(hi[d_l], hi2[d_l])) / 2
            at[:, d_w] = (lo[d_w] + hi[d_w]) / 2 + width * np.array([-0.5, 0, 0.5]) * (1 - 1e-6)
            if not np.all(_geometry(o, 1.0).inside(*at.T)):
                continue
        facing.append(float(lo2[n] if lo2[n] > pos else hi2[n]))
    for side, wall in enumerate(spec["boundaries"]["xyz"[n]]):
        if wall == "pec":
            facing.append(float(lines[n][0 if side == 0 else -1]) / k)
    return d_w, width, min(facing, key=lambda q: abs(q - pos), default=np.inf)


def _mesh_advice(spec: dict, lines: list, k: float, gaps: list, crowded: list, box: tuple,
                 asks: dict, refused: str = "") -> list:
    """What the grid lacks around thin conducting strips, round cavities, the gaps between
    strips and edges that lie close together, as sentences that say what to change.

    Args:
        lines: The grid lines along x, y and z, in micrometres.
        gaps: What the grid did with the gaps, from ``meshing.gaps_of``.
        crowded: The edges that keep a grid line because of another edge, from
            ``meshing.crowded_edges_of``.
        box: The two corners of the domain, in micrometres.
        asks: Gets the numbers of the sentences, see ``Built.mesh_asks``.
    """
    unit, metals = spec["unit"], _metal_faces(spec)
    out, told = [], set()
    for o, n, pos, lo, hi in _metal_sheets(spec):
        name = o.get("name", "a metal sheet")
        d_w, width, other = _strip_and_ground(spec, metals, lo, hi, n, pos, lines, k)
        if width <= 0 or abs(other - pos) > STRIP_REACH * width:
            continue
        x = np.asarray(lines[n]) / k
        i = int(np.argmin(np.abs(x - pos)))
        toward = 1 if other > pos else -1
        if not (0 <= i + toward < x.size):
            continue
        cell = abs(float(x[i + toward] - x[i]))
        across = int(np.sum((np.asarray(lines[d_w]) / k > lo[d_w] + 1e-9 * width)
                            & (np.asarray(lines[d_w]) / k < hi[d_w] - 1e-9 * width))) + 1
        if cell > STRIP_ADVISE * width:
            # the object between the strip and the conductor it faces takes the request
            mid = 0.5 * (lo + hi)
            mid[n] = 0.5 * (pos + other)
            between = None
            for q in spec["objects"]:
                qlo, qhi = bounds(q)
                if (not is_metal(q["material"], spec) and q.get("name")
                        and np.all(mid >= qlo) and np.all(mid <= qhi)):
                    between = (q["name"], float(qhi[n] - qlo[n]))
            want = STRIP_CELL * width
            text = (f"mesh: {name!r} is {width:.4g} {unit} wide and the cells between it and the "
                    f"conductor it faces are {cell:.4g} {unit} thick along {'xyz'[n]}, "
                    f"{cell / width:.2g} of its width. The impedance of such a strip comes out "
                    "low (about 5 % at a third of the width, 10 % at two thirds); cells of a "
                    f"sixth of the width ({want:.3g} {unit}) keep it within 2 %.")
            if between:
                cells = [0, 0, 0]
                cells[n] = int(np.ceil(between[1] / want - 1e-9))
                text += _ask(asks, {between[0]: cells})
            out.append(text)
        if across < STRIP_CELLS_ACROSS:
            told.add(name)
            cells = [0, 0, 0]
            cells[d_w] = 4
            out.append(f"mesh: {name!r} has {across} cell{'s' if across != 1 else ''} across its "
                       f"width of {width:.4g} {unit}; a strip over a ground plane needs "
                       f"{STRIP_CELLS_ACROSS} or more." + (_ask(asks, {name: cells}) if "name" in o else ""))
    thin = _wire_advice(spec, lines, k, box, gaps, asks, refused)
    return (out + _foil_advice(spec, lines, k) + _round_advice(spec, lines, k)
            + _gap_advice(gaps, unit, k, asks) + thin
            + (_edge_advice(spec, crowded, k, box, told, gaps, asks) if crowded else []))


def _ends(lines: list, k: float, box: tuple) -> np.ndarray:
    """The two corners of the domain, from ``box`` or else from the grid ``lines``, both in micrometres."""
    return np.asarray(box if len(box) else [[x[0] for x in lines], [x[-1] for x in lines]], dtype=float) / k


def _has_neighbour(spec: dict, metals: list, ends, lo, hi, n: int, pos: float, d_w: int,
                   width: float) -> bool:
    """Whether a conductor lies in the plane of a strip, beside it over a part of its length and within
    :data:`STRIP_REACH` widths: the grounds of a coplanar line, the second strip of a pair, or a conducting
    wall. ``metals``: the two corners of every piece of metal; ``ends``: those of the domain."""
    near, d_l, slack = STRIP_REACH * width, 3 - n - d_w, 1e-9 * width
    for side, wall in enumerate(spec["boundaries"]["xyz"[d_w]]):
        if wall == "pec" and abs(ends[side][d_w] - (lo, hi)[side][d_w]) <= near:
            return True
    return any(lo2[n] - slack <= pos <= hi2[n] + slack and lo2[d_l] < hi[d_l] and hi2[d_l] > lo[d_l]
               and slack < max(lo2[d_w] - hi[d_w], lo[d_w] - hi2[d_w]) <= near for lo2, hi2 in metals)


def _strips_alone(spec: dict, lines: list, k: float, box: tuple) -> list:
    """The strips far from any conductor that have cells thicker than :data:`WIRE_CELL` widths next to them,
    for every plane the narrowest one: object, normal axis, position, width, the cell, and whether the
    description says itself how large the cells of that plane are (a ``max_step`` of one of its strips)."""
    from openem.scene import meshing

    ends = _ends(lines, k, box)
    metals = [o for o in spec["objects"] if is_metal(o["material"], spec)]
    corners = [bounds(o) for o in metals]
    boxes = [c if o["shape"] == "box" else None for o, c in zip(metals, corners)]
    faces, narrow, own = _metal_faces(spec), {}, set()
    for o, n, pos, lo, hi in _metal_sheets(spec):
        d_w, width, other = _strip_and_ground(spec, faces, lo, hi, n, pos, lines, k)
        if (width <= 0 or abs(other - pos) <= STRIP_REACH * width
                or _has_neighbour(spec, corners, ends, lo, hi, n, pos, d_w, width)):
            continue
        if o.get("name") in spec["mesh"].get("max_step", {}):
            own.add((n, pos))
        free = meshing._sheet_faces([m is o for m in metals].index(True), boxes)[1]
        tol = 1e-9 * (ends[1] - ends[0])
        widths = [float(hi[d] - lo[d]) for d in range(3)
                  if all(free[d]) and lo[d] > ends[0][d] + tol[d] and hi[d] < ends[1][d] - tol[d]]
        if widths and min(widths) < narrow.get((n, pos), (np.inf,))[0]:
            narrow[n, pos] = (min(widths), o)
    out = []
    for (n, pos), (width, o) in narrow.items():
        x = np.asarray(lines[n]) / k
        i = int(np.argmin(np.abs(x - pos)))
        cell = float(np.max(np.diff(x[max(i - 1, 0):i + 2])))
        if cell > WIRE_CELL * width * (1 + 1e-6):
            out.append((o, n, pos, width, cell, (n, pos) in own))
    return out


def _beside(n: int, pos: float, width: float, gaps: list, k: float) -> tuple[float, list]:
    """The cells that a strip of ``width`` far from any conductor gets on both sides of its plane, thin enough
    for the ``gaps`` of that plane as well (from ``meshing.gaps_of``), and these gaps."""
    there = [g for g in gaps
             if g["normal_axis"] == n and abs(g["lo"][n] / k - pos) <= 1e-9 * width and _unheld(g)]
    return min([WIRE_CELL * width, *(0.99 * g["needs"] / k for g in there)]), there


def _finer_beside(spec: dict, lines: list, k: float, box: tuple, gaps: list) -> tuple[list, list]:
    """Regions of the mesh with finer cells on both sides of the strips of :func:`_strips_alone`, except where
    the description has cells of its own for them, and a note for each. The cells in the plane stay."""
    unit, regions, notes = spec["unit"], [], []
    for o, n, pos, width, cell, own in _strips_alone(spec, lines, k, box):
        if own:
            continue
        step = np.full(3, np.inf)
        step[n] = _beside(n, pos, width, gaps, k)[0]
        (lo, hi), by = bounds(o), np.where(np.isfinite(step), step, 0.0)
        name = o.get("name", "a metal strip")
        regions.append(mesh.Region((lo - by) * k, (hi + by) * k, snap=False, name=name, step=step * k))
        why = "as the gap in its plane needs" if step[n] < WIRE_CELL * width else "half its width"
        notes.append(f"mesh: the cells on both sides of {name!r} are {step[n]:.3g} {unit} thick along "
                     f"{'xyz'[n]}, {why}, in place of {cell:.3g} {unit}: a strip that stands far from any "
                     "conductor acts wider than drawn in thick cells. A mesh.max_step for the strip takes the "
                     "place of this.")
    return regions, notes


def _wire_advice(spec: dict, lines: list, k: float, box: tuple, gaps: list, asks: dict,
                 refused: str = "") -> list:
    """What to say where the cells next to a narrow strip far from any conductor are too thick for it all the
    same: because the description asks for them, or because the mesher ``refused`` finer ones, for this
    reason. One sentence a plane. The cells it asks for hold the ``gaps`` of that plane too (from
    ``meshing.gaps_of``), which are then marked as ``told``. ``asks`` gets the numbers of the sentences, see
    ``Built.mesh_asks``."""
    unit, out = spec["unit"], []
    for o, n, pos, width, cell, own in _strips_alone(spec, lines, k, box):
        if cell <= WIRE_BESIDE * width:
            continue
        text = (f"mesh: {o.get('name', 'a metal strip')!r} is {width:.4g} {unit} wide, stands far from any "
                f"conductor and has cells of {cell:.4g} {unit} next to it along {'xyz'[n]}, "
                f"{cell / width:.2g} times its width. It acts wider than drawn: the resonance of a strip "
                "dipole comes out 0.3 % low at once the width and 1.2 % low at three and a half times.")
        if not own:
            out.append(f"{text} Cells of half its width could not be made ({refused}).")
            continue
        if o.get("name"):                           # the two axes of its plane stay as they are
            lo, hi = bounds(o)
            step = np.minimum(np.minimum(hi - lo, np.subtract(*_ends(lines, k, box)[::-1])),
                              spec["mesh"]["max_step"].get(o["name"], np.inf))
            step[n], there = _beside(n, pos, width, gaps, k)
            for gap in there:
                gap["told"] = True
            step = asks.setdefault("max_step", {})[o["name"]] = [float(f"{v:.3g}") for v in step]
            text += f" Set mesh.max_step to {{{json.dumps(o['name'])}: {step}}}."
        out.append(text)
    return out


def _foil_advice(spec: dict, lines: list, k: float) -> list:
    """Boxes of metal that are drawn as thick as a foil: what that costs, and how to write them.

    The cases ``strip_block_*`` of the validation measure it on a 50 ohm microstrip line whose
    strip is a box 35 um thick with one or two cells across it. The strip loses 34 to 45 % too
    little, as a sheet without a thickness does: nothing stands for the current that crowds at
    the edges of a box. The impedance is 2 to 8 % below that of the sheet with 24 to 6 cells
    across the strip: the mesh places the free edges of a sheet (the one-third rule) and leaves
    those of a box on the grid lines. And the time step is 2.4 to 6 times shorter. A box thinner
    than the cells around it has no cell of its own, and the grid cannot draw it as a body.

    With ``mesh.corners`` the field at the edges is accounted for, and what remains is that of cells
    beside the box that are wider than it is thick.
    """
    unit, corners = spec["unit"], spec["mesh"].get("corners")
    x = [np.asarray(a) / k for a in lines]
    found: dict = {}             # label of the metal: [(name, thickness, its cell, other cells)]
    for i, o in enumerate(spec["objects"]):
        if (o["shape"] != "box" or not is_metal(o["material"], spec)
                or solved_inside(o["material"], spec)):
            continue
        lo, hi = bounds(o)
        n = int(np.argmin(hi - lo))
        t, next_size = np.sort(hi - lo)[:2]
        if not 0 < t < FOIL_WIDTH * next_size:
            continue
        inside = x[n][(x[n] > lo[n] - 1e-9 * t) & (x[n] < hi[n] + 1e-9 * t)]
        if inside.size <= FOIL_CELLS + 1:
            cell = float(np.diff(inside).min()) if inside.size > 1 else math.inf
            others = min(float(np.diff(x[a]).min()) for a in range(3) if a != n)
            if corners and inside.size > 1 and others <= 1.01 * t:
                continue
            found.setdefault(material_label(o["material"]), []).append(
                (o.get("name", f"objects[{i}]"), float(t), cell, others,
                 properties(o["material"], spec)))
    out = []
    for label, boxes in found.items():
        names = [repr(b[0]) for b in boxes[:3]]
        names = ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]
        if len(boxes) > 3:
            names += f" and {len(boxes) - 3} more"
        thin, metal = min(b[1] for b in boxes), boxes[0][4]
        text = (f"mesh: {names} ({label}) {'is a box' if len(boxes) == 1 else 'are boxes'} "
                f"{thin:.4g} {unit} thick")
        if all(math.isinf(cell) for _, _, cell, _, _ in boxes):
            text += (", thinner than the cells of the grid there: a foil drawn with its "
                     "thickness, which the grid cannot draw as a body.")
        elif corners:
            text += (": a foil drawn with its thickness, and the cells beside it are wider than it is thick. "
                     "\"corners\" wants them no wider: with cells two to six times as wide the strip of a "
                     "microstrip line loses 10 to 26 % too little.")
        else:
            text += ": a foil drawn with its thickness. On a 50 ohm microstrip line "
            if not metal.get("pec"):
                text += ("such a strip loses a third to nearly a half too little, as a sheet "
                         "without a thickness does, because nothing stands for the current "
                         "that crowds at the edges of a box. Its impedance also")
            else:
                text += "the impedance of such a strip"
            text += (" comes out below that of a sheet, by 8 % with 6 cells across the strip "
                     "and 2 % with 24, because the mesh places the free edges of a sheet with "
                     "a correction and leaves those of a box on the grid lines. With \"conformal\": true "
                     "and \"corners\": true in mesh the field at the edges of the box is accounted for, "
                     "which wants cells beside it no wider than it is thick.")
            if any(cell < 0.5 * others for _, _, cell, others, _ in boxes):
                text += " Its thin cells also shorten the time step of the whole run."
        text += (" Draw a sheet instead: size 0 along the thin side, on the face that carries "
                 "the current (the face towards the board)")
        if not metal.get("pec") and "thickness" not in metal:
            text += f", and give the material \"thickness\": {thin:.4g}"
        out.append(text + ".")
    return out


def _round_advice(spec: dict, lines: list, k: float) -> list:
    """What the grid does to cylinders of a dielectric that are cut into metal (cavities), as
    sentences that say what to change."""
    out, objects = [], spec["objects"]
    order = placing_order(spec)
    for at, i in enumerate(order):
        o = objects[i]
        if o["shape"] != "cylinder" or is_metal(o["material"], spec) or "name" not in o:
            continue
        lo, hi = bounds(o)
        inside = False                                  # the last object placed around it is metal
        for j in order[:at]:
            qlo, qhi = bounds(objects[j])
            if np.all(qlo <= lo) and np.all(qhi >= hi) and np.all(qhi > qlo):
                metal = properties(objects[j]["material"], spec)
                inside = is_metal(metal, spec) and not spec["mesh"]["conformal"]
        if not inside:
            continue
        w = "xyz".index(o["axis"])
        across = None
        for d in range(3):
            if d != w:
                x = np.asarray(lines[d]) / k
                n = int(np.sum((x > lo[d]) & (x < hi[d]))) + 1
                across = n if across is None else min(across, n)
        low = 2 * ROUND_WALL / across
        if low > ROUND_ADVISE:
            cells = [int(np.ceil(2 * ROUND_WALL / ROUND_ADVISE))] * 3
            cells[w] = 0
            out.append(f"mesh: {o['name']!r} is a round cavity in metal and the grid follows its "
                       f"wall in steps: with {across} cells across its diameter the wall acts up "
                       f"to {ROUND_WALL:g} cell farther out, and resonances whose currents run around "
                       f"it come out about {100 * low:.2g} % low. Set mesh.conformal to true, or "
                       "mesh.min_cells to "
                       f"{{{json.dumps(o['name'])}: {cells}}} to bring that to "
                       f"{100 * ROUND_ADVISE:g} %.")
    return out


def _further(o: dict, d: int, side: int, at: float, by: float, port: dict | None = None) -> dict:
    """The object ``o`` continued by ``by`` along axis ``d``, on the low side (0) or the high one (1),
    where it reaches the plane ``at`` and a flat face of it ends there or behind; else ``o`` itself. A mesh
    that passes the window of ``port`` by is no part of its guide and stays as it is, too."""
    limits, out, tol = bounds(o), -1.0 if side == 0 else 1.0, 1e-9 * max(abs(at), by)
    end, start = limits[side][d], limits[1 - side][d]
    if o["shape"] == "sphere" or out * (end - at) < -tol or out * (start - at) > tol:
        return o
    if o["shape"] == "mesh":
        return o if port and _passes_by(o, d, at, 10 * tol, port) else _further_mesh(o, d, out, at, by, tol)
    o = dict(o)
    if o["shape"] == "box":
        o["size"], o["center"] = list(o["size"]), list(o["center"])
        if not o["size"][d] > 0:
            return o                                        # a wall at the port, not a part of the guide
        o["size"][d] += by
        o["center"][d] += out * by / 2
    elif "xyz".index(o["axis"]) == d:
        if o["shape"] == "cylinder":
            if o["length"] > 0:
                o["length"], o["center"] = o["length"] + by, list(o["center"])
                o["center"][d] += out * by / 2
        elif o["range"][1] > o["range"][0]:
            o["range"] = [v + (out * by if i == side else 0.0) for i, v in enumerate(o["range"])]
    elif o["shape"] == "polygon":
        u = [a for a in range(3) if a != "xyz".index(o["axis"])].index(d)

        def longer(outline):
            points = []
            for p, q in zip(outline, outline[1:] + outline[:1]):
                points.append(p)
                if max(abs(p[u] - end), abs(q[u] - end)) <= tol:
                    points += [[v + (out * by if i == u else 0.0) for i, v in enumerate(r)]
                               for r in (p, q)]
            return points

        o["vertices"] = longer(o["vertices"])
        if "holes" in o:
            o["holes"] = [longer(h) for h in o["holes"]]
    return o


def _passes_by(o: dict, d: int, at: float, near: float, port: dict) -> bool:
    """Whether a mesh stays clear of the guide of a wave port: its cross-sections ``near`` before and behind
    the plane ``at`` neither meet the window of the port nor go round it. The window reaches up to the
    conductor of its guide; it counts as a tenth larger here, for one that stops a little short of it."""
    points, across = np.array(o["vertices"], dtype=float), [a for a in range(3) if a != d]
    flat = (points[:, across] - np.take(port["center"], across)) / (0.55 * np.take(port["size"], across))
    a = np.array(o["faces"])[:, [0, 1, 2]].ravel()
    b = np.array(o["faces"])[:, [1, 2, 0]].ravel()
    for height in (points[:, d] - at - near, points[:, d] - at + near):
        cut = (height[a] > 0) != (height[b] > 0)            # the two sides of a triangle that go through
        share = (height[a] / np.where(cut, height[a] - height[b], 1.0))[cut, None]
        p, q = (flat[a[cut]] * (1 - share) + flat[b[cut]] * share).reshape(-1, 2, 2).swapaxes(0, 1)
        # a piece p-q of the outline and the square of -1 to 1 lie apart along an axis or across the piece
        normal = (q - p)[:, ::-1] * [1, -1]
        meets = ((np.minimum(p, q) <= 1) & (np.maximum(p, q) >= -1)).all(axis=1) & (
            np.abs((normal * p).sum(axis=1)) <= np.abs(normal).sum(axis=1))
        if meets.any():
            return False
        ways = 0                                            # from the middle that end at the outline
        for u, v in ((0, 1), (1, 0)):
            over = (p[:, v] > 0) != (q[:, v] > 0)
            where = (p[over, u] * q[over, v] - q[over, u] * p[over, v]) / (q[over, v] - p[over, v])
            ways += int((where > 0).any()) + int((where < 0).any())
        if ways == 4:
            return False
    return True


def _further_mesh(o: dict, d: int, out: float, at: float, by: float, tol: float) -> dict:
    """:func:`_further` for a mesh: its flat end is moved on, and walls follow from the rim of it. One that
    only touches the plane ``at`` stays as it is."""
    points, faces = np.array(o["vertices"], dtype=float), np.array(o["faces"])
    beyond = out * (points[:, d] - at)
    a, b, c = (points[faces[:, i]] for i in range(3))
    across = np.cross(b - a, c - a)
    size = np.linalg.norm(across, axis=1)
    end = (beyond >= beyond.max() - tol)[faces].all(axis=1) & (np.abs(across[:, d]) > 0.5 * size)
    bent = (beyond > tol)[faces].any(axis=1) & ~end & (np.abs(across[:, d]) > 1e-6 * size)
    if bent.any() or beyond.max() > tol and not end.any():
        raise SpecError(
            f"the mesh {o.get('name', '')!r} bounds the guide of a wave port at {'xyz'[d]} = {at:g}, but it "
            "does not go straight on to one flat end behind it, so it cannot be continued into the absorber: "
            "cut it off flat in that plane, or put a box, a cylinder or a polygon there")
    if not end.any():
        return o
    _, same = np.unique(points, axis=0, return_inverse=True)    # triangles may have corners of their own
    same = same.ravel()
    sides = np.concatenate([faces[end][:, [i, (i + 1) % 3]] for i in range(3)])
    _, which, count = np.unique(np.sort(same[sides], axis=1), axis=0, return_index=True, return_counts=True)
    p, q = sides[which[count % 2 == 1]].T
    far, n = points.copy(), len(points)
    far[:, d] += out * by
    faces[end] += n
    walls = np.concatenate([np.stack([p, q, q + n], axis=1), np.stack([p, q + n, p + n], axis=1)])
    return {**o, "vertices": np.concatenate([points, far]).tolist(),
            "faces": np.concatenate([faces, walls]).tolist()}


def _where_it_leaves(o: dict, d: int, side: int, d_lo, d_hi) -> list:
    """An object at one side of the domain: ``[(its box there, how much thinner it is than that along each
    axis)]``. A polygon whose sides are slanted has one for each part of it that the side cuts."""
    low, high = bounds(o)
    if o["shape"] != "polygon" or o["axis"] == "xyz"[d]:
        return [((low, high), (1.0, 1.0, 1.0))]
    w = "xyz".index(o["axis"])
    level = (d_lo[d], d_hi[d])[side] + (1, -1)[side] * 1e-6 * float(np.max(np.asarray(d_hi) - d_lo))
    across, out = 3 - w - d, []
    for a, b, slant in films.cuts([o["vertices"], *o.get("holes", [])], int(d > across), level):
        box = low.copy(), high.copy()
        box[0][across], box[1][across] = a, b
        out.append((box, tuple(slant if e == across else 1.0 for e in range(3))))
    return out


def _films_that_leave(spec: dict, d_lo, d_hi, band: tuple, k: float, called) -> tuple[list, dict]:
    """``(warnings, {axis: [low side, high side]})`` for the films of metal that leave the domain from ``d_lo``
    to ``d_hi`` through a perfectly matched layer and are thin enough to carry a wave that grows in it
    (:mod:`openem.films`). ``called`` gives the name of an object by its number. A slanted film that leaves
    through a "slow_absorber" goes on in it, and may come to another side there."""
    from openem import em

    f0, depth, sides, asks, found = 0.5 * (band[0] + band[1]), {}, spec["boundaries"], {}, {}
    index = math.sqrt(max(complex(_medium(spec["background"], spec, band).eps_model(band[0])).real, 1e-12))
    waves = max(ABSORBER_WAVES, em.Absorber().num_layers / spec["mesh"]["cells_per_wavelength"])
    deep = waves * C0 / band[0] / index * 1e6 / k
    for i, o in enumerate(spec["objects"]):
        p = properties(o["material"], spec)
        if not by_axis(p) and _permittivity_at(p, spec, f0).real < 0:
            depth[i] = films.skin_depth(_medium(o["material"], spec, band).eps_model(f0), f0) / k
    walls = tuple((d, side) for d, a in enumerate("xyz") for side in (0, 1) if sides[a][side] in ("pec", "pmc"))
    seen = None
    while seen != (seen := json.dumps(asks)):                # until no side is added to those asked for
        slow = np.array([[kind == "slow_absorber" for kind in asks.get(a, sides[a])] for a in "xyz"])
        for d, a in enumerate("xyz"):
            beside = np.arange(3) != d
            low, high = d_lo - deep * (slow[:, 0] & beside), d_hi + deep * (slow[:, 1] & beside)
            for side in (0, 1):
                if sides[a][side] not in ("pml", "absorber"):
                    continue
                which, boxes, slants = [], [], []
                for i in depth:
                    for box, slant in _where_it_leaves(spec["objects"][i], d, side, low, high):
                        which.append(i), boxes.append(box), slants.append(slant)
                for j, wide in films.thickness(boxes, low, high, d, side, walls, slants).items():
                    if wide < films.THIN * depth[which[j]]:
                        names, at = found.setdefault(
                            f"{wide:.4g} {spec['unit']} thick, {wide / depth[which[j]]:.2g}", ({}, {}))
                        names[called(which[j])] = at[a + "-+"[side]] = None
                        asks.setdefault(a, list(sides[a]))[side] = "slow_absorber"
    return [f"{', '.join(names)}: a film of metal {wide} of its skin depth, leaves the domain at {', '.join(at)}. "
            "A film this thin carries a wave that can grow in a \"pml\" and in an \"absorber\" until the run ends "
            f"without a result. Take \"boundaries\": {json.dumps({**sides, **asks})}"
            for wide, (names, at) in found.items()], asks


def _crystals_that_leave(spec: dict, d_lo, d_hi, called, asks: dict) -> list:
    """The warnings for the crystals that leave the domain through a perfectly matched layer, in which some of
    their waves can grow; ``asks`` of :func:`_films_that_leave` gets the sides. Along a plane wave at an angle
    no other kind of side is offered."""
    sides, names, at = spec["boundaries"], {}, {}
    slanted = {s["axis"] for s in spec["sources"] if "angle" in s}
    for i, o in enumerate(spec["objects"]):
        p = properties(o["material"], spec)
        if not by_axis(p) or max(p["permittivity"]) <= (1 + films.UNEVEN) * min(p["permittivity"]):
            continue
        low, high = bounds(o)
        for d, a in enumerate("xyz"):
            for side, leaves in enumerate((low[d] <= d_lo[d], high[d] >= d_hi[d])):
                if leaves and sides[a][side] in ("pml", "absorber") and a not in slanted:
                    names[called(i)] = at[a + "-+"[side]] = None
                    asks.setdefault(a, list(sides[a]))[side] = "slow_absorber"
    return [f"{', '.join(names)}: a crystal whose permittivity is not the same in all directions, leaves the "
            f"domain at {', '.join(at)}. In a long run some of its waves can grow in a \"pml\" and in an "
            "\"absorber\" until it ends without a result. Take "
            f"\"boundaries\": {json.dumps({**sides, **asks})}"] if names else []


def _through_wave_ports(spec: dict, room: float) -> tuple[dict, dict]:
    """The description with everything that ends in the plane of a wave port or behind it continued far
    past it: a guide that stops before the end of the absorber reflects every wave. And
    ``{(axis, side): end}``: where the domain ends on the side of each port, ``room`` behind it."""
    ends, objects = {}, spec["objects"]
    for p in spec["ports"]:
        if not _goes_on(p):
            continue
        d, side = p["size"].index(0.0), 0 if p["direction"] == "+" else 1
        at, out = p["center"][d], -1.0 if side == 0 else 1.0
        if spec["boundaries"]["xyz"[d]][side] not in OPEN:
            raise SpecError(f"port {p['name']!r}: the guide of a wave port goes on into the absorber, so "
                            f"the {('low', 'high')[side]} {'xyz'[d]} side of the domain has to be \"pml\" or "
                            "\"absorber\", or \"slow_absorber\" for a film of metal")
        far = at + out * room
        ends[d, side] = (min, max)[side](ends.get((d, side), far), far)
        objects = [_further(o, d, side, at, 100.0 * room, p) for o in objects]
    return ({**spec, "objects": objects} if ends else spec), ends


def _equal_cells(sim, axis: str, center, size, k: float, number: int):
    """``sim`` with so many equal cells along an axis."""
    from openem import em

    d = "xyz".index(axis)
    lines = np.linspace(center[d] - size[d] / 2, center[d] + size[d] / 2, number + 1) * k
    return sim.updated_copy(grid_spec=sim.grid_spec.updated_copy(
        **{f"grid_{axis}": em.CustomGridBoundaries(coords=tuple(lines.tolist()))}))


def _check_through(spec: dict, center, size) -> None:
    """Every object has to go through the domain along the axis of one cell."""
    axis = spec["mesh"]["one_cell"]
    d = "xyz".index(axis)
    low, high = center[d] - size[d] / 2, center[d] + size[d] / 2
    for i, o in enumerate(spec["objects"]):
        lo, hi = (float(v[d]) for v in bounds(o))
        through = o["shape"] == "box" or o.get("axis") == axis
        near = 1e-9 * size[d]
        if lo < high and hi > low and not (through and lo <= low + near and hi >= high - near):
            raise SpecError(f"mesh.one_cell: nothing may change along {axis}, and "
                            f"{o.get('name', f'objects[{i}]')} does not go through the domain from {low:g} to "
                            f"{high:g} with one cross-section")


def _across_a_period(sim, spec: dict, ports: list) -> list:
    """Warns of wave ports whose modes are found between walls that the model does not have."""
    from openem import rf

    out = []
    for p in ports:
        if not isinstance(p, rf.WavePort):
            continue
        for d, a in enumerate("xyz"):
            if p.size[d] > 0 and spec["boundaries"][a][0] == "periodic" and sim.grid.num_cells[d] > 1:
                out.append(f"port {p.name!r} reaches across {a}, whose sides are periodic, and the modes of "
                           "a wave port are found between conducting walls: a field along those walls is "
                           f"missing. If nothing changes along {a}, set mesh.one_cell to \"{a}\"")
    return out


def _mode_note(sim, port, freqs, name: str) -> str:
    """One sentence on the mode of a wave port; refuses a mode that does not travel in the band."""
    from openem import em, waveports
    from openem.scene import guided

    ends = [float(f) for f in (min(freqs), max(freqs))]
    try:
        this, modes = waveports.modes_at(sim, port, ends, port.mode_spec(em))
    except ValueError as e:
        if port.polarization is None:
            raise
        raise SpecError(f"port {name!r}: {e}") from None
    low, high = (float(m.n_eff[port.mode_index].real) for m in modes)
    # 8.686 dB for a factor e of the field
    lost = [8.685889638 * float(guided.attenuation(this, m, f)[port.mode_index]) for m, f in zip(modes, ends)]
    told = (f" It loses {lost[0]:.3g} and {lost[1]:.3g} dB per metre of the guide there."
            if min(lost) > 1e-6 else "")                                      # NaN, or no loss
    which = (f"mode {port.mode_index} of its guide" if port.near_index is None else
             f"the mode of its guide closest to the index {port.near_index:g}")
    if port.polarization is not None:
        which += (f", of the pair {port.mode_index} and {port.mode_index + 1} the one with its mean electric "
                  f"field at {port.polarization:g} degrees from {'x' if port.axis else 'y'}")
    return (f"port {name!r}: a wave port on {which}, whose effective index is "
            f"{low:.4g} at {ends[0] / 1e9:.4g} GHz and {high:.4g} at {ends[1] / 1e9:.4g} GHz.{told} Its "
            "S-parameters refer to this mode")


def _kinds_note(ports, drive, feeds) -> list:
    """What the amplitudes mean where lumped ports and wave ports are driven in one run, as a list of one
    sentence; empty otherwise."""
    from openem import rf

    driven = [p for p in ports if feeds and p.name in drive]
    wave = [p.name for p in driven if isinstance(p, rf.WavePort)]
    if len(wave) in (0, len(driven)):
        return []
    watts = ", ".join(f"{p.name!r} {1e3 / (8 * p.impedance):.3g} mW" for p in driven if p.name not in wave)
    return ["ports of both kinds are driven in one run: at an amplitude of 1 the source of a lumped port is "
            f"1 V and can give {watts}, and that of a wave port ({', '.join(map(repr, wave))}) sends in 1 W"]


def _loose_ends(sim, flat: list, spec: dict, k: float) -> list:
    """Warnings for the ports and elements of ``flat``, ``(name, description)``, whose ends do not lie on
    conductors, or only with a part of their width: what hangs in the air carries no current, but counts
    in the voltage and in the resistance."""
    from openem import em
    from openem.scene import media

    # a metal that is solved inside is no perfect conductor on the grid, but a port may end on it
    solid = [st.updated_copy(medium=em.PECMedium()) if solved_inside(o["material"], spec) else st
             for st, o in zip(sim.structures, (spec["objects"][i] for i in placing_order(spec)))]
    sample, out = None, []
    for name, p in flat:
        if p.get("type") == "wave":
            continue
        d, c, s = "xyz".index(p["voltage_axis"]), np.array(p["center"]), np.array(p["size"])
        for side, sign in enumerate((-1.0, 1.0)):
            end = c[d] + sign * s[d] / 2
            if spec["boundaries"]["xyz"[d]][side] == "pec" and abs(
                    end * k - sim.bounds[side][d]) <= 1e-9 * max(sim.size):
                continue
            if sample is None:
                sample = media.pec_point_sample_sim(sim.updated_copy(structures=solid))
            across = [[end] if a == d else s[a] * (np.arange(9) - 4) / 9 if s[a] else [0.0]
                      for a in range(3)]
            points = [v.ravel() for v in np.meshgrid(*across)]
            u, v = (d + 1) % 3, (d + 2) % 3
            turn = np.radians(p.get("turn", 0.0))
            points[u], points[v] = (points[u] * np.cos(turn) - points[v] * np.sin(turn) + c[u],
                                    points[u] * np.sin(turn) + points[v] * np.cos(turn) + c[v])
            on = media.in_conductor(sample, [x * k for x in points]).mean()
            if on > 0.9:
                continue
            port = name.startswith("port")
            out.append(
                f"{name}: its {('lower', 'upper')[side]} end, at {'xyz'[d]} = {end:g} {spec['unit']}, "
                + (f"does not touch a conductor. {'A port' if port else 'An element'} has to span the gap "
                   "between two conductors" if on == 0 else
                   f"lies on a conductor with {100 * on:.0f} % of its width only, and the rest shifts "
                   + ("the impedance it sees, and the S-parameters miss a part of the power" if port
                      else "its value")
                   + ". Move it inwards or make it narrower, on a round wire no wider than a square inside "
                     "the circle"))
    return out


def _drive(drive, ports: list) -> list | dict:
    """The entry ``drive`` of a description: the names of the ports to drive one run each, or
    ``{"together": [...]}`` with the feed of every port that is driven in one run."""
    names = [p["name"] for p in ports]

    def known(name, path):
        if name not in names:
            raise SpecError(f"{path} names the port {name!r}, which is not among {names}")
        return name

    if not isinstance(drive, dict):
        drive = names if drive == "all" else ([drive] if isinstance(drive, str) else list(drive))
        if names and not drive:
            raise SpecError("drive names no port")
        return [known(name, "drive") for name in drive]
    _keys(drive, "drive", ("together",), ("together",))
    if not isinstance(drive["together"], (list, tuple)):
        raise SpecError("drive.together must be a list")
    feeds = []
    for i, entry in enumerate(drive["together"]):
        path = f"drive.together[{i}]"
        entry = {"port": entry} if isinstance(entry, str) else entry
        _keys(entry, path, ("port", "amplitude", "phase", "delay"), ("port",))
        feeds.append({"port": known(entry["port"], path),
                      "amplitude": _num(entry.get("amplitude", 1.0), f"{path}.amplitude", above=0.0),
                      "phase": _num(entry.get("phase", 0.0), f"{path}.phase"),
                      "delay": _num(entry.get("delay", 0.0), f"{path}.delay", low=0.0)})
    fed = [feed["port"] for feed in feeds]
    if len(fed) < 2 or len(set(fed)) != len(fed):
        raise SpecError("drive.together lists two ports or more, each of them once")
    return {"together": feeds}


def _seated(sim, ports: list, unit: str, k: float, told: list) -> tuple[list, list, list]:
    """The ports where they stand on the grid (:func:`openem.scene.ports.seated`), what to say of those that
    were moved, and the warnings for those that still have columns of cells in the air and are not among the
    warnings ``told``."""
    from openem.ports import LumpedPort
    from openem.scene.ports import seated, standing

    stand = seated(sim, ports)
    lumped = [(p, q) for p, q in zip(ports, stand) if isinstance(p, LumpedPort)]
    notes, warnings = [], []
    for (p, q), (many, good) in zip(lumped, standing(sim, [q for _, q in lumped])):
        if p is not q:
            far = float(np.linalg.norm(np.subtract(q.center, p.center))) / k
            notes.append(f"port {p.name!r}: moved by {far:.3g} {unit}, no more than a cell, to stand on the "
                         "conductors with all its cells: their slanted edges run in steps on the grid")
        elif 0 < good < many and not any(w.startswith(f"port {p.name!r}") for w in told):
            warnings.append(f"port {p.name!r}: of its {many} columns of cells {many - good} end in the air, "
                            "beside the conductors as they are on the grid. They take power that the "
                            "S-parameters miss. Move the port inwards, make it narrower or the cells there "
                            "smaller")
    return stand, notes, warnings


def _check_ports(sim, ports, drive, pulse, k: float, unit: str, freqs=None, feeds=None) -> list:
    """Refuse here what a run would refuse about the ports on this grid, while the description
    can still be changed: a port on an outer face of the domain, or one the grid cannot hold.
    Returns what there is to say about wave ports."""
    from openem import ports as ports_core
    from openem import rf
    from openem.scene import boundaries

    lo, hi = (np.array(b) for b in sim.bounds)
    tol = 1e-9 * float(np.max(hi - lo))
    room = ("A port needs room on both sides: leave space between it and that face "
            "(domain.padding, or a larger domain.size)")
    guides = [p for p in ports if isinstance(p, rf.WavePort)]
    lumped = [p for p in ports if p not in guides]
    for p in lumped:
        for d in range(3):
            if d != p.voltage_axis and p.size[d] == 0 and min(
                    abs(p.center[d] - lo[d]), abs(p.center[d] - hi[d])) <= tol:
                raise SpecError(f"port {p.name!r} lies on the outer face of the domain at "
                                f"{'xyz'[d]} = {p.center[d] / k:g} {unit}. {room}")
    try:
        grid = boundaries.build_grid(sim)
        for p in lumped:
            ports_core.locate(grid, p)
        rf.attach(sim, ports, drive=drive, source_time=pulse, freqs=freqs, **(feeds or {}))
        return [_mode_note(sim, p, freqs, p.name) for p in guides] + _kinds_note(ports, drive, feeds)
    except Exception as exc:
        words = " ".join(str(exc).split())[:600]
        if "touches the outer boundary" in words:
            words += ". " + room
        raise SpecError(words if words.startswith("port ") else f"ports: {words}") from None


def _struck(sim, ports: list, spec: dict, k: float, band: tuple, notes: list):
    """The simulation with the dipoles and the records for what rings in it, and with its ports as loads."""
    from openem import resonance, rf

    lumped = [p for p in ports if not isinstance(p, rf.WavePort)]
    if lumped:
        _check_ports(sim, lumped, None, None, k, spec["unit"])
        sim = rf.attach(sim, lumped)
    at, time = spec["resonances"]["at"], spec["run"]["time"]
    try:
        at = resonance.places(sim) if at == "auto" else np.array(at) * k
    except ValueError as exc:
        raise SpecError(f"resonances: {exc}") from exc
    sim = resonance.ring(sim, band, at, None if time == "auto" else time)
    told = ", ".join(str([float(f"{x:.4g}") for x in p]) for p in at / k)
    notes.append(f"resonances: a dipole and a record of the field at each of {told}; the field rings for "
                 f"{(sim.run_time - sim.monitors[-1].start) * 1e9:.4g} ns after the pulse")
    if ports:
        notes.append(f"resonances: {', '.join(p.name for p in ports)} load the structure and are not "
                     "driven, so the quality factors are the loaded ones")
    return sim


def _fed(drive: list | dict) -> tuple[list, dict]:
    """The names of the driven ports, and how they are fed where they are driven together."""
    if not isinstance(drive, dict):
        return drive, {}
    together = drive["together"]
    return [feed["port"] for feed in together], {
        "feeds": {feed["port"]: feed["amplitude"] * cmath.exp(1j * math.radians(feed["phase"]))
                  for feed in together},
        "delays": {feed["port"]: feed["delay"] for feed in together}}


def _sheet_advice(spec: dict) -> list:
    """Warnings on sheets of a metal with a loss, one for every metal, for finite elements."""
    labels = {material_label(o["material"]): None for o in spec["objects"] if sheet_axis(o) is not None
              and properties(o["material"], spec).get("conductivity", 0.0) >= METAL_SIGMA}
    return [f"{label}: the current of a sheet crowds at its rim, and without a thickness nothing but the "
            "size of the elements there stops it, so the loss is a rough one. Draw the sheet as a box with "
            "the thickness of the foil, or make it \"pec\" where its loss does not matter"
            for label in labels]


def _about_elements(spec: dict, sim, ports: list) -> str:
    """One sentence on how finite elements solve a description."""
    sweep = spec["run"]["sweep"]
    which = ("it looks for the resonances of the band" if "resonances" in spec else
             "it solves at every frequency of the band" if not (ports and sweep) else
             "it solves at as many frequencies of the band as it takes until the S-parameters move by no "
             f"more than {sweep:g}")
    return (f"solver: finite elements of order {spec['mesh']['order']} on tetrahedra, made when the run "
            f"starts; {which}. Losses follow the frequency")


def _through_the_middle(sim, names: list) -> list:
    """Regions of the mesh that put a line into the middle of every round conductor (a cylinder along an axis,
    a ball) which has no edge of the grid in it: the lines at its ends are outside of it all around."""
    from openem.scene import thin

    return [mesh.Region(*sim.structures[t.index].geometry.bounds, cells=t.cure[1], name=names[t.index])
            for t in thin.lost(sim) if t.cure[:1] == ("min_cells",)
            and type(sim.structures[t.index].geometry).__name__ in ("Cylinder", "Sphere")]


def _unresolved(sim, names: list, unit: str, k: float) -> list:
    """A warning for every object that ends within two cells of an absorbing layer or is thinner than the
    cells across it, for every conductor that has no edge of the grid in it or is in several pieces there, and
    for every slanted wall of a conductor that the field gets through; ``names`` are those of the structures
    of ``sim``."""
    from openem.scene import ends, thin

    out = [f"{names[t.index]}: {ends.how(t, unit, k)}" for t in ends.near(sim)]
    for t in thin.layers(sim):
        name, axis, thick = names[t.index], "xyz"[t.axis], f"{t.thickness / k:.4g}"
        cells = [int(a == t.axis) for a in range(3)]
        out.append(
            f"{name}: it is {thick} {unit} thick along {axis}, in cells of {t.cell / k:.4g} {unit}. "
            "The grid does not hold a layer that is thinner than its cell with its own strength: "
            f"{thin.effect(sim)}. Give it a cell of its own with \"mesh\": {{\"min_cells\": {{\"{name}\": "
            f"{cells}}}}}, which takes a shorter time step; a resistive film can be a sheet of a material "
            "with \"sheet_resistance\"")

    def down(size: float) -> float:
        """A size in um in the unit of the description, rounded down to two digits."""
        digits = 10.0 ** (math.floor(math.log10(size / k)) - 1)
        return float(f"{math.floor(size / k / digits * (1 + 1e-9)) * digits:.2g}")

    def setting(key: str, name: str, per_axis) -> str:
        cells = [down(v) for v in per_axis] if key == "max_step" else list(per_axis)
        return f'"mesh": {json.dumps({key: {name: cells}})}'

    walls = thin.walls(sim)
    leaky = {w.index for w in walls}
    gone = [t for t in thin.lost(sim) if t.index not in leaky]
    for t in gone:
        cure = "Draw it thicker, or give it smaller cells with \"mesh\": {\"max_step\": ...}"
        if t.cure:
            cure = "Give it cells of its own with " + setting(t.cure[0], names[t.index], t.cure[1])
        out.append(f"{names[t.index]}: {thin.nowhere(t, unit, k)}. On the grid it carries no current there, and "
                   f"what it joins is not joined. {cure}")
    for t in thin.broken(sim):
        if t.index not in leaky | {g.index for g in gone}:
            out.append(f"{names[t.index]}: on the grid it is not in one piece. It is "
                       f"{thin.apart(t, unit, k)}. No current passes there, nor to what it touches there. "
                       "Give it " + setting("max_step", names[t.index], t.step))
    for w in walls:
        name = names[w.index]
        out.append(
            f"{name}: its wall is {w.thickness / k:.3g} {unit} thick, which is {w.cells:.2g} cells, and a wall "
            f"with this slant has to be {w.need:.2g} cells thick: thinner, it has openings on the grid that the "
            f"field gets through. Give it {setting('max_step', name, [w.step] * 3)}, or draw "
            f"the wall thicker, at least {w.need * w.thickness / w.cells / k:.3g} {unit} on this grid")
    return out


def build(spec: dict) -> Built:
    """The simulation a description stands for, on OpenEM's own grid.

    Raises:
        SpecError: the description is wrong (see :func:`normalize`), a part lies outside the
            domain, a port does not fit the grid, or the grid would be larger than
            ``mesh.max_cells``.
    """
    from openem import em

    from openem import rf
    from openem.em.fitted import fit
    from openem.scene import meshing, surface

    given = spec = normalize(spec)
    fem = spec.get("solver") == "fem"
    if fem:                          # its media are those of each frequency
        spec = {**spec, "loss": "wideband"}
    k = LENGTH[spec["unit"]]
    freqs = frequencies(spec)
    f_lo, f_hi = float(freqs.min()), float(freqs.max())
    f0 = 0.5 * (f_lo + f_hi)
    # the cells behind a wave port: a few more than it needs, of the largest size there is
    spec, port_ends = _through_wave_ports(
        spec, 7.0 * C0 / f_hi / spec["mesh"]["cells_per_wavelength"] / (k * 1e-6))
    ports = [_port(p, k) for p in spec["ports"]]
    notes, warnings = [], []

    def called(i: int) -> str:
        return spec["objects"][i].get("name", f"objects[{i}]")

    order = placing_order(spec)
    for i, j in _on_surface(spec).items():
        notes.append(f"{called(i)}: placed on {called(j)} although it is listed before it; a "
                     "sheet on the surface of an object stays metal")
    # an object inside a later box of another material is replaced as a whole
    for n, i in enumerate(order):
        lo, hi = bounds(spec["objects"][i])
        tol = 1e-9 * max(np.abs([lo, hi]).max(), 1e-30)
        for j in order[n + 1:]:
            cover = spec["objects"][j]
            if cover["shape"] != "box" or cover["material"] == spec["objects"][i]["material"]:
                continue
            c_lo, c_hi = bounds(cover)
            if np.all(lo >= c_lo - tol) and np.all(hi <= c_hi + tol):
                warnings.append(f"{called(i)}: {called(j)}, which is listed after it, covers it "
                                f"completely, so it has no effect. List it after {called(j)}")
                break

    structures = []
    for i in order:
        o = spec["objects"][i]
        structures.append(em.Structure(geometry=_geometry(o, k), name=o.get("name"),
                                       medium=_medium(o["material"], spec, (f_lo, f_hi))))
    wide = spec.get("loss") == "wideband"
    for i, o in enumerate(spec["objects"]):
        tan = None if fem else properties(o["material"], spec).get("loss_tangent")
        if tan and wide:
            said = _loss_tangent_over_the_band(
                o.get("name", f"objects[{i}]"), properties(o["material"], spec), f_lo, f_hi)
            notes.extend(said[0])
            warnings.extend(said[1])
        elif tan:
            text = (f"{o.get('name', f'objects[{i}]')}: the loss is modelled as a conductivity, "
                    f"which gives the loss tangent {tan:g} at {f0 / 1e9:.4g} GHz, the middle of "
                    "the band")
            if f_hi > LOSS_BAND * f_lo:
                warnings.append(
                    f"{text}. Away from there the loss is off: the material acts as a loss "
                    f"tangent of {tan * f0 / f_lo:.2g} at {f_lo / 1e9:.4g} GHz and of "
                    f"{tan * f0 / f_hi:.2g} at {f_hi / 1e9:.4g} GHz. For the loss at one "
                    "frequency, simulate a narrow band around it")
            else:
                notes.append(text)
        tan = properties(o["material"], spec).get("magnetic_loss_tangent")
        if tan:
            text = (f"{o.get('name', f'objects[{i}]')}: the magnetic loss tangent {tan:g} holds at "
                    f"{f0 / 1e9:.4g} GHz, the middle of the band, and changes as the inverse of the "
                    "frequency")
            (warnings if f_hi > LOSS_BAND * f_lo else notes).append(text)
    tables = {}
    for what in (spec["background"], *(o["material"] for o in spec["objects"])):
        if "permittivity_table" in (p := properties(what, spec)):
            tables[json.dumps(p)] = material_label(what), p
    for name, p in tables.values():
        medium, off = fit(*_table(p, spec))
        text = (f"{name}: its permittivity_table is taken as a sum of {len(getattr(medium, 'poles', ()))} "
                f"poles, which stays within {100 * off:.2g} % of it")
        if off > TABLE_MISSED:
            warnings.append(f"{text}. No sum of resonances comes closer to values that scatter, or whose "
                            "loss does not go with the way their real part changes")
        else:
            notes.append(text)
    told = set()
    sheets: dict = {}                  # per metal that some sheet is made of: its narrowest sheet
    for o in spec["objects"]:
        if sheet_axis(o) is not None:
            label = material_label(o["material"])
            sheets[label] = min(sheets.get(label, math.inf), sorted(np.subtract(*bounds(o)[::-1]))[1])
    for o in spec["objects"]:
        metal = properties(o["material"], spec)
        sigma = metal.get("conductivity", 0.0)
        label = material_label(o["material"])
        if fem or sigma < METAL_SIGMA or label in told:
            continue
        told.add(label)
        if metal.get("solve_inside"):
            depth = [1e6 / math.sqrt(math.pi * f * MU0 * metal.get("permeability", 1.0) * sigma)
                     for f in (f_lo, f_hi)]
            notes.append(
                f"{label}: a metal whose inside is part of the grid. Its skin depth is {depth[0]:.3g} um at "
                f"{f_lo / 1e9:.4g} GHz and {depth[1]:.3g} um at {f_hi / 1e9:.4g} GHz; where the current "
                "crowds at its surface, its loss needs cells of half a skin depth there or smaller "
                "(mesh.min_cells, mesh.max_step). Without \"solve_inside\" a metal is a perfect conductor "
                "with a surface resistance, which suits a body several skin depths thick")
            continue
        # by the formula of the solver, which knows the thickness of a thin foil
        medium = _medium(o["material"], spec, (f_lo, f_hi))
        mohm = [1e3 * surface.surface_resistance(medium, f) for f in (f_lo, f0, f_hi)]
        depth = 1e6 / math.sqrt(math.pi * f_lo * MU0 * metal.get("permeability", 1.0) * sigma)
        text = (f"{label}: a metal with a finite conductivity is a perfect conductor on the "
                f"grid whose faces lose power with the surface resistance of the middle of the "
                f"band, {mohm[1]:.3g} milliohm per square at {f0 / 1e9:.4g} GHz. This holds for "
                f"a conductor several skin depths thick ({depth:.2g} um at {f_lo / 1e9:.4g} GHz)")
        if wide:
            # the solver takes the resistance of the middle of the band along the square root
            # of the frequency (openem.scene.surface)
            low, high = (mohm[1] * math.sqrt(f / f0) for f in (f_lo, f_hi))
            text = (f"{label}: a metal with a finite conductivity is a perfect conductor on the "
                    "grid whose faces carry the surface impedance of the metal over the band: a "
                    "resistance that grows as the square root of the frequency, from "
                    f"{low:.3g} milliohm per square at {f_lo / 1e9:.4g} GHz to {high:.3g} at "
                    f"{f_hi / 1e9:.4g} GHz, with a reactance of the same size. This holds for a "
                    f"conductor several skin depths thick ({depth:.2g} um at "
                    f"{f_lo / 1e9:.4g} GHz)")
        foil = metal.get("thickness")
        if foil is not None:
            text += (f". The rim of a sheet loses as that of a foil {foil:g} {spec['unit']} "
                     "thick with a square end, a foil that is thin against the width of the "
                     "sheet")
            # a foil that thin with a resistance that is not small against free space
            ohm = 1e-3 * mohm[1]
            film = "" if ohm < FILM_OHM else (
                f". At {ohm:.3g} ohm per square it is a film that lets part of the field "
                f"through ({200 * ohm / (2 * ohm + MU0 * C0):.0f} % of a wave that meets it head "
                "on), which a perfect conductor with a loss on its faces does not show: the "
                "two sides of the sheet stay apart")
            if foil * k < FOIL_DEPTHS * depth and wide:
                warnings.append(
                    f"{label}: a thickness of {foil:g} {spec['unit']} is {foil * k / depth:.2g} "
                    f"skin depths at {f_lo / 1e9:.4g} GHz. The surface resistance at the middle "
                    "of the band is then that of a foil of this thickness with its current on "
                    "one face. Over the band it still goes as the square root of the frequency, "
                    "which a foil this thin does not follow towards the low end, where it loses "
                    "more than that; and the loss at the rim, which is worked out for a foil "
                    "several skin depths thick, is a rough estimate" + film)
            elif foil * k < FOIL_DEPTHS * depth:
                warnings.append(
                    f"{label}: a thickness of {foil:g} {spec['unit']} is {foil * k / depth:.2g} "
                    f"skin depths at {f_lo / 1e9:.4g} GHz. The surface resistance is then that "
                    "of a foil of this thickness with its current on one face, and the loss at "
                    "the rim, which is worked out for a foil several skin depths thick, is a "
                    "rough estimate" + film)
            width = sheets.get(label, math.inf)
            if foil > FOIL_WIDTH * width:
                warnings.append(
                    f"{label}: a foil {foil:g} {spec['unit']} thick is not thin against a sheet "
                    f"{width:g} {spec['unit']} wide. Such a foil carries its current over more "
                    "surface than a sheet, and the loss comes out too high by about 1.5 times "
                    f"the thickness over the width ({150 * foil / width:.0f} %)")
        elif label in sheets:
            rim = (f"{label}: at the rim of a sheet the current crowds closer to the edge than "
                   "the grid resolves, and what stops it there is the thickness of the foil. "
                   "Without one the strip of a 50 ohm microstrip line loses a third to two "
                   "fifths too little. Give the material the thickness of the foil in "
                   f"{spec['unit']}, as in \"thickness\": {35.0 / k:g} for 35 um")
            warnings.append(rim)
        if wide:
            notes.append(text)
        elif f_hi > LOSS_BAND * f_lo:
            warnings.append(
                f"{text}. Away from the middle the loss is off: the surface resistance is "
                f"{mohm[0]:.3g} milliohm at {f_lo / 1e9:.4g} GHz and {mohm[2]:.3g} milliohm at "
                f"{f_hi / 1e9:.4g} GHz. For the loss at one frequency, simulate a narrow band "
                "around it")
        else:
            notes.append(text)

    # the domain: as given, or the objects, the ports and the dipoles plus air around them
    boxes = [bounds(o) for o in given["objects"]]
    flat = [(f"port {p['name']!r}", p) for p in spec["ports"]]
    flat += [(f"element {e['name']!r}", e) for e in spec.get("elements", ())]
    boxes += [(np.array(p["center"]) - np.array(p["size"]) / 2,
               np.array(p["center"]) + np.array(p["size"]) / 2) for _, p in flat]
    boxes += [(np.array(q["center"], dtype=float), np.array(q["center"], dtype=float))
              for q in spec["sources"] if q["type"] == "dipole"]
    others = ([bounds(o) for o in spec["objects"]]
              + [b for b, (_, p) in zip(boxes[len(given["objects"]):], flat) if not _goes_on(p)]
              + boxes[len(given["objects"]) + len(flat):])
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    parts_lo, parts_hi = lo.copy(), hi.copy()
    dom = spec["domain"]
    if "size" in dom:
        center, size = np.array(dom["center"]), np.array(dom["size"])
    else:
        if dom["padding"] == "auto":
            # around a scatterer there is the box with its wave and another one for the far field
            held = any("box" in s for s in spec["sources"])
            pad = np.full((3, 2), (0.5 if held else 0.25) * C0 / f0 / (k * 1e-6))
            notes.append(f"domain: {'half' if held else 'a quarter of'} a wavelength at the middle of "
                         f"the band ({pad[0, 0]:.4g} {spec['unit']}) of air on every side of the objects")
            for d, a in enumerate("xyz"):          # the period of something without an end
                if held and spec["boundaries"][a][0] == "periodic":
                    pad[d] = 0.0
        else:
            pad = np.array(dom["padding"], dtype=float)
        # a conducting wall sits on the objects themselves (a ground plane), not at a distance
        for d, a in enumerate("xyz"):
            for side in range(2):
                if spec["boundaries"][a][side] in ("pec", "pmc") and dom["padding"] == "auto":
                    pad[d, side] = 0.0
        lo, hi = lo - pad[:, 0], hi + pad[:, 1]
        center, size = (lo + hi) / 2, hi - lo
    if port_ends:
        ends = [center - size / 2, center + size / 2]
        for (d, side), at in port_ends.items():
            # the guide goes on there, so nothing but it lies behind the port
            ends[side][d] = at if "size" not in dom else (min, max)[side](ends[side][d], at)
        center, size = (ends[0] + ends[1]) / 2, ends[1] - ends[0]
    if not np.all(size > 0):
        raise SpecError("the domain has no extent along "
                        f"{[a for a, s in zip('xyz', size) if not s > 0]}; give domain.size or a "
                        "padding")
    if "modes" in spec:                  # a slice of the guide
        d = "xyz".index(spec["modes"]["axis"])
        center[d] = spec["modes"].get("position", center[d])
        size[d] = SLICE * C0 / f_hi / (k * 1e-6)
    d_lo, d_hi = center - size / 2, center + size / 2
    tol = 1e-9 * float(np.max(size))
    # The edges on the upper conducting wall of an axis are the wall's, not a sheet's: the grid
    # keeps none there, so a lossy sheet on that wall loses nothing (openem.scene.surface).
    for i, o in enumerate(spec["objects"]):
        metal = properties(o["material"], spec)
        if metal.get("pec") or metal.get("conductivity", 0.0) < METAL_SIGMA or "solve_inside" in metal:
            continue
        o_lo, o_hi = bounds(o)
        for d, a in enumerate("xyz"):
            if (o_lo[d] == o_hi[d] and abs(o_hi[d] - d_hi[d]) <= tol
                    and spec["boundaries"][a][1] == "pec"):
                warnings.append(
                    f"{called(i)}: this metal sheet lies on the conducting wall of the domain "
                    f"at {a} = {d_hi[d]:g} {spec['unit']}, where the wall holds the field and "
                    "the sheet loses no power. Give the domain room on that side (domain.size, "
                    "or a padding), so that the wall lies a cell or more beyond the sheet")
    leaving, side_asks = ([], {}) if fem or "modes" in spec else _films_that_leave(
        spec, d_lo, d_hi, (f_lo, f_hi), k, called)
    warnings += leaving
    if not fem and "modes" not in spec:
        warnings += _crystals_that_leave(spec, d_lo, d_hi, called, side_asks)
    for name, p in flat:
        c, s = np.array(p["center"]), np.array(p["size"])
        if np.any(c - s / 2 < d_lo - tol) or np.any(c + s / 2 > d_hi + tol):
            raise SpecError(f"{name} reaches outside the domain "
                            f"[{d_lo.tolist()} .. {d_hi.tolist()}]")

    pulse = rf.default_source_time(freqs, ports=ports)
    # a plane wave at an angle is the only source there is (normalize), of beams the steepest counts
    tilted = max((s for s in spec["sources"] if "angle" in s), key=lambda s: abs(s["angle"]), default=None)
    beams = [s for s in spec["sources"] if s["type"] == "gaussian_beam"]
    if tilted is not None:
        pulse = _tilted_pulse(tilted, f_lo, f_hi, f0, spec, notes)
    if any(s["polarization"] in TURNS for s in spec["sources"]):
        notes.append("plane wave: it is the sum of two waves of the same strength, a quarter of a period "
                     "apart, so fields and fluxes are those of twice the intensity of a wave along one axis. "
                     "Shares of its power and cross-sections do not depend on that")
    sources = []
    held = None                      # the corners of the box that holds a plane wave, and of what is in it
    for s, lag in [part for s in spec["sources"] for part in _turning(s)]:
        late = pulse.updated_copy(phase=pulse.phase + lag) if lag else pulse
        if "box" in s:
            held = _incident_box(s, spec, others, d_lo, d_hi)
            through = [called(i) for i, _ in enumerate(spec["objects"]) if any(
                others[i][0][d] <= d_lo[d] or others[i][1][d] >= d_hi[d] for d in range(3))]
            if fem and through:
                raise SpecError('"solver": "fem" does not have a plane wave that passes '
                                f'{", ".join(through)}: with it every object ends inside the domain. Or '
                                'leave "solver" out, which solves this with FDTD')
            frame = em.Box.from_bounds(*(tuple(x * k) for x in held[:2]))
            first = [a for a in "xyz" if a != s["axis"]][0]
            turn = ({name: v for name, v in _tilt(s).items() if name != "num_freqs"} if "angle" in s
                    else {"pol_angle": 0.0 if s["polarization"] == first else np.pi / 2})
            sources.append(em.TFSF(center=frame.center, size=frame.size, source_time=late,
                                   injection_axis="xyz".index(s["axis"]), direction=s["direction"],
                                   **turn))
        elif s["type"] == "plane_wave":
            w = "xyz".index(s["axis"])
            pos = center * k
            pos[w] = s["position"] * k
            extent = [em.inf] * 3
            extent[w] = 0
            # the polarization angle is measured from the first of the two transverse axes
            first = [a for a in "xyz" if a != s["axis"]][0]
            sources.append(em.PlaneWave(center=tuple(pos), size=tuple(extent), source_time=late,
                                        direction=s["direction"],
                                        **(_tilt(s) if "angle" in s else {
                                            "pol_angle": 0.0 if s["polarization"] == first
                                            else np.pi / 2})))
        elif s["type"] == "gaussian_beam":
            sources.append(_beam_source(s, k, late))
        else:
            sources.append(em.PointDipole(center=tuple(np.array(s["center"]) * k),
                                          polarization="E" + s["polarization"],
                                          source_time=pulse))

    background = _medium(spec["background"], spec, (f_lo, f_hi))
    edges = {}
    cell = {}                        # of every axis with periodic sides: phase in turns, length
    for d, a in enumerate("xyz"):
        low, high = spec["boundaries"][a]
        turns = spec["boundaries"].get("phase", {}).get(a, 0.0) / 360.0
        if (tilted is not None and low == "periodic" and a != tilted["axis"]
                and (a == tilted["towards"] or not isinstance(tilted["towards"], str))):
            # the phase the wave has across the cell at the middle of the band, as Tidy3D
            # counts it
            turns = float(em.Boundary.bloch_from_source(
                source=sources[0], domain_size=float(size[d] * k), axis=d,
                medium=background if held is None else _medium(
                    _entered(tilted, held, spec, others, d_lo, d_hi), spec, (f_lo, f_hi))
            ).minus.bloch_vec)
            turns = turns if abs(turns) > 1e-12 else 0.0                    # across the way it is tilted
        if turns:
            edges[a] = em.Boundary.bloch(bloch_vec=turns)
            notes.append(f"boundaries: the fields of two neighbouring cells along {a} differ in "
                         f"phase by {360.0 * turns:.5g} degrees, at every frequency")
        else:
            layers = (_absorber_layers(tilted, a, f_lo, f0, notes)
                      if "pml" in (low, high) and held is None and not fem
                      else None)
            edges[a] = em.Boundary(minus=_boundary(low, layers), plus=_boundary(high, layers))
        if low == "periodic":
            cell[a] = (turns, float(size[d] * k) * 1e-6)
    boundary_spec = em.BoundarySpec(**edges)
    if cell and any(set(OPEN) & set(spec["boundaries"][a]) for a in "xyz"):
        # what the pulse excites well: the band and one standard deviation of its spectrum more
        more = 0.0 if fem else pulse.fwidth
        starts = _order_starts(cell, float(np.sqrt(complex(background.eps_model(f0))).real),
                               f_lo - more, f_hi + more)
        if starts:
            in_hz = "frequency" in spec
            unit = spec["frequency"]["unit"] if in_hz else spec["unit"]
            warnings.append(_order_warning(
                starts, sorted(cell),
                lambda f: (f"{f / FREQUENCY[unit]:.4g} {unit}" if in_hz
                           else f"a wavelength of {C0 / f / (k * 1e-6):.4g} {unit}"), fem))
    if tilted is not None and held is None and not beams:
        w = "xyz".index(tilted["axis"])
        inside = [called(i) for i, o in enumerate(spec["objects"])
                  if bounds(o)[0][w] < tilted["position"] < bounds(o)[1][w]
                  and material_label(o["material"]) != material_label(spec["background"])]
        if inside:
            warnings.append(
                f"plane wave: its plane at {tilted['axis']} = {tilted['position']:g} "
                f"{spec['unit']} passes through {', '.join(inside)}. The angle and the phase "
                "between the cells are those of a wave in the background material: start the "
                "wave where there is nothing but the background")

    monitors = []
    unit_f = FREQUENCY[spec["frequency"]["unit"]] if "frequency" in spec else None
    far_fields = []
    for m in spec["monitors"]:
        if "frequencies" in m:
            mf = (np.array(m["frequencies"]) * unit_f if unit_f
                  else C0 / (np.array(m["frequencies"]) * k * 1e-6))
            if np.any(mf < f_lo * (1 - 1e-9)) or np.any(mf > f_hi * (1 + 1e-9)):
                raise SpecError(f"monitor {m['name']!r}: its frequencies must lie inside the band")
        else:
            mf = freqs if m["type"] in ("flux", "diffraction") else np.array([f0])
        if m["type"] == "far_field":
            if abs(np.sqrt(complex(background.eps_model(f0))).imag) > 0:
                raise SpecError(f"monitor {m['name']!r}: there is no far field in a background that "
                                "absorbs, since what arrives far away depends on the distance")
            feeds = _feeds(spec, others, d_lo, d_hi)
            for (d, side), (at, _) in feeds.items():
                (parts_lo, parts_hi)[side][d] = at
            endless = _endless(spec, others, d_lo, d_hi,
                               spec["sources"][0]["axis"] if held is not None else None)
            if endless is not None:
                if feeds:
                    raise SpecError(f"monitor {m['name']!r}: the far field over layers without end is not "
                                    "available for a structure that the guide of a wave port feeds")
                if fem:
                    raise SpecError('"solver": "fem" does not have the far field over layers without end '
                                    f"(monitor {m['name']!r}). Or leave \"solver\" out, which solves this "
                                    "with FDTD")
                surfaces, stack = _stack(spec, *endless, others, d_lo, d_hi)
                parts_lo, parts_hi = _beside_layers(endless, surfaces, others, d_lo, d_hi)
            if held is not None:
                # around the box of the wave; a layer that leaves the domain still does so
                parts_lo, parts_hi = np.minimum(parts_lo, held[0]), np.maximum(parts_hi, held[1])
            record, faces = far_field_box(m["name"], np.sort(mf), spec, parts_lo, parts_hi,
                                          d_lo, d_hi, k, feeds=feeds)
            if endless is not None:
                record |= _over_layers(m["name"], endless[0], surfaces, stack, record, spec, (f_lo, f_hi),
                                       k, notes, warnings)
                for i in endless[1]:                   # the absorber goes on with the layer
                    at, (o_lo, o_hi) = order.index(i), others[i]
                    far = 2 * float(np.max(size))
                    o_lo = np.where(o_lo < d_lo, np.minimum(o_lo, d_lo - far), o_lo)
                    o_hi = np.where(o_hi > d_hi, np.maximum(o_hi, d_hi + far), o_hi)
                    structures[at] = structures[at].updated_copy(
                        geometry=em.Box.from_bounds(tuple(o_lo * k), tuple(o_hi * k)))
            if m.get("whole"):
                if not record["walls"]:
                    raise SpecError(f'monitor {m["name"]!r}: "whole" is for a model with "pec" or '
                                    '"pmc" walls')
                record["whole"] = True
            if held is not None:
                # what the objects take out of the wave goes in through a surface between them and the box
                wave = spec["sources"][0]
                record["wave"] = {"axis": wave["axis"], "direction": wave["direction"],
                                  "w_per_m2": WAVE_INTENSITY * len(_turning(wave)),
                                  "taken": f"{m['name']}__taken"}
                if "angle" in wave:
                    record["wave"] |= {"angle": wave["angle"], "towards": wave["towards"], "middle_hz": f0}
                if endless is not None and any(e is not None and e.imag > 1e-9 * abs(e)
                                               for e in record["layers"]["permittivity"][0]):
                    record["wave"]["layers_absorb"] = True
                    notes.append(f"monitor {m['name']!r}: the layers absorb power of the wave with and "
                                 "without the objects, so there is no absorption cross-section")
                frame = em.Box.from_bounds(*(tuple(0.5 * (a + b) * k) for a, b in zip(held[:2], held[2:])))
                faces = [*faces, em.FluxMonitor(center=frame.center, size=frame.size, freqs=record["freqs"],
                                                name=record["wave"]["taken"])]
            far_fields.append(record)
            monitors += faces
            continue
        if m["type"] == "diffraction":
            w = "xyz".index(m["axis"])
            if not d_lo[w] < m["position"] < d_hi[w]:
                raise SpecError(f"monitor {m['name']!r}: its position {m['axis']} = "
                                f"{m['position']:g} lies outside the domain "
                                f"({d_lo[w]:g} .. {d_hi[w]:g} {spec['unit']})")
            pos = center * k
            pos[w] = m["position"] * k
            extent = [em.inf] * 3
            extent[w] = 0
            monitors.append(em.DiffractionMonitor(
                center=tuple(pos), size=tuple(extent), freqs=list(np.sort(mf)), name=m["name"],
                normal_dir=m["direction"]))
            continue
        c, s = tuple(np.array(m["center"]) * k), tuple(np.array(m["size"]) * k)
        cls = em.FluxMonitor if m["type"] == "flux" else em.FieldMonitor
        monitors.append(cls(center=c, size=s, freqs=list(np.sort(mf)), name=m["name"]))

    time = spec["run"]["time"]
    if time == "auto":
        time = max(200.0 / f0, 30.0 / f_lo)
        if tilted is not None:
            # longer by what the pulse is longer than the longest one of a wave head on
            time += max(0.0, _duration(pulse.fwidth) - _duration(0.1 * f0))
        # and not before the whole pulse has crossed a wide domain, and back
        slowest = _slowest([background, *(st.medium for st in structures)], f0)
        time = max(time, _duration(pulse.fwidth) + 2 * float(np.linalg.norm(size)) * k * 1e-6 * slowest / C0)
        if port_ends:
            time += _duration(pulse.fwidth)
    # Metal is a staircase unless the mesh asks for the conformal treatment
    # (openem/scene/conformal.py), which takes 30 % off the time step as Tidy3D's does. Without it
    # that would only add time steps.
    # what the solver is asked to hold over the whole band
    over_band = {key: [f_lo, f_hi] for key, wanted in (
        (wideband.BAND, spec.get("loss") == "wideband"),
        (oblique.BAND, tilted is not None and not beams and held is None))
        if wanted}
    conformal = spec["mesh"]["conformal"]
    if conformal:
        over_band[CONFORMAL] = True
        if spec["mesh"].get("corners"):
            over_band[CORNERS] = True
    sim = em.Simulation(center=tuple(center * k), size=tuple(size * k), run_time=float(time),
                        structures=structures, sources=sources, monitors=monitors,
                        medium=background,
                        boundary_spec=boundary_spec, shutoff=spec["run"]["shutoff"],
                        subpixel=em.SubpixelSpec(
                            metal=em.VolumetricAveraging(),
                            pec=em.PECConformal() if conformal else em.Staircasing(),
                            lossy_metal=em.SurfaceImpedance(
                                timestep_reduction=em.PECConformal().timestep_reduction if conformal
                                else 0.0)),
                        grid_spec=em.GridSpec.uniform(dl=float(np.max(size)) * k / 10),
                        **({"attrs": {ATTRS_KEY: over_band}} if over_band else {}))

    for s, source in zip(beams, sources if beams else ()):
        warnings += _beam_advice(s, source, sim, spec, d_lo, d_hi, f_lo)
    elements = [_lumped(e, k) for e in spec.get("elements", ())]
    if fem:
        sim = sim.updated_copy(lumped_elements=elements, grid_spec=em.GridSpec.uniform(
            dl=min(float(np.max(size)) * k / SAMPLES, C0 * 1e6 / f_hi / SAMPLES_PER_WAVELENGTH)))
        warnings += _loose_ends(sim, flat, spec, k) + _sheet_advice(spec)
        drive, feeds = _fed(spec["drive"])
        notes.append(_about_elements(spec, sim, ports))
        notes += [f"{name}: a line, which is solved as a strip a quarter of its length wide, or less where "
                  "its conductors are narrower" for name, p in flat if np.count_nonzero(p["size"]) == 1]
        msh = spec["mesh"]
        if not msh["edges"]:
            warnings.append("mesh.edges is 0: the elements at the sharp edges of metals are as large as "
                            "elsewhere, and resonances and S-parameters can be far off. Compare with 1")
        return Built(spec=given, sim=sim, ports=ports, drive=drive, feeds=feeds, freqs=freqs, scale=k,
                     notes=notes, warnings=warnings, far_fields=far_fields, fem=dict(
                         order=msh["order"], density=msh["density"], max_elements=msh["max_elements"],
                         edges=msh["edges"], finest=msh["finest"] * k,
                         sizes={name: min(step) * k for name, step in msh.get("max_step", {}).items()},
                         sweep=spec["run"]["sweep"]))
    # a port and an element need grid lines on their faces, a cell or more across the gap, and two
    # across a width; a wave port one in its plane
    regions = []
    for kind, p in [("port", p) for p in ports] + [("element", e) for e in elements]:
        c, s = np.array(p.center), np.array(p.size)
        if isinstance(p, rf.WavePort):
            regions.append(mesh.Region(c - s / 2, c + s / 2, snap=[d == p.axis for d in range(3)],
                                       name=f"{kind} {p.name}"))
            continue
        if getattr(p, "is_turned", False):          # no line of the grid can lie on its sides
            s, step = np.array(p.extent), np.full(3, np.inf)
            step[list(p.across)] = min(p.size[d] for d in p.across if p.size[d] > 0) / 3
            regions.append(mesh.Region(c - s / 2, c + s / 2, step=step, cells=1, name=f"{kind} {p.name}",
                                       snap=[d == p.voltage_axis for d in range(3)]))
            continue
        s = np.array(getattr(p, "extent", p.size))
        cells = [2 if s[d] > 0 else 0 for d in range(3)]
        cells[p.voltage_axis] = 1
        regions.append(mesh.Region(c - s / 2, c + s / 2, cells=cells, name=f"{kind} {p.name}"))
    msh = spec["mesh"]
    for i, o in enumerate(spec["objects"]):
        depth = fades_over(o["material"], spec, 0.5 * (f_lo + f_hi))
        step = msh.get("max_step", {}).get(o.get("name"), depth and [depth / (METAL_CELLS * k)] * 3)
        if step:
            (o_lo, o_hi), step = bounds(o), np.array(step)
            beside = np.where(o_hi > o_lo, 0, step)             # a flat object: one cell on either side
            regions.append(mesh.Region((o_lo - beside) * k, (o_hi + beside) * k, snap=False,
                                       name=o.get("name", f"objects[{i}]"), step=step * k))
    gap_cells = None if msh["gap_cells"] == "auto" else msh["gap_cells"]

    def gridded():
        try:
            return meshing.auto_grid(sim, msh["cells_per_wavelength"], freq_max=f_hi,
                                     grading=msh["grading"], min_cells=msh["min_cells"],
                                     # the cells along an axis that gets one of them count below
                                     extra_regions=regions, max_cells=msh["max_cells"] * 10 ** (
                                         4 if "one_cell" in msh else 0),
                                     edge_correction=msh["edge_correction"], gap_cells=gap_cells)
        except mesh.MeshError as exc:
            raise SpecError(f"mesh: {exc}") from exc

    on_grid = gridded()
    if more := _through_the_middle(on_grid, [called(i) for i in order]):
        regions += more
        on_grid = gridded()
        notes.append("mesh: two cells across " + ", ".join(region.name for region in more) + ": a round "
                     "conductor that is a single cell across has nothing of the grid in it and would carry "
                     "no current")

    def gaps_there():
        return meshing.gaps_of(sim, f_hi, msh["cells_per_wavelength"], msh["min_cells"], gap_cells,
                               msh["grading"], regions) if msh["edge_correction"] else []

    gaps = gaps_there()
    finer, said = _finer_beside(spec, [np.asarray(on_grid.grid.boundaries.to_dict[a]) for a in "xyz"], k,
                                on_grid.bounds, gaps)
    refused = ""
    if finer:
        regions += finer
        try:
            on_grid, gaps = gridded(), gaps_there()
            notes += said
        except SpecError as exc:                                # too many cells, for one: a warning says so
            del regions[-len(finer):]
            refused = str(exc).removeprefix("mesh: ")
    crowded = meshing.crowded_edges_of(
        sim, msh["cells_per_wavelength"], freq_max=f_hi, grading=msh["grading"],
        min_cells=msh["min_cells"], extra_regions=regions,
        gap_cells=gap_cells) if msh["edge_correction"] else []
    sim = on_grid
    if "modes" in spec:
        sim = _equal_cells(sim, spec["modes"]["axis"], center, size, k, 4)
        cells = [n for a, n in zip("xyz", sim.grid.num_cells) if a != spec["modes"]["axis"]]
        if math.prod(cells) > SLICE_CELLS:
            raise SpecError(f"modes: the cross-section would have {cells[0]} x {cells[1]} cells, and "
                            f"{SLICE_CELLS:,} is the most. A mode fades within a few wavelengths of what "
                            "guides it: make the domain smaller, or take fewer cells per wavelength")
    if "one_cell" in msh:
        _check_through(spec, center, size)
        sim = _equal_cells(sim, msh["one_cell"], center, size, k, 1)
        cells = sim.grid.num_cells
        if math.prod(cells) > msh["max_cells"]:
            raise SpecError(f"mesh: the grid would have {' x '.join(str(n) for n in cells)} cells, more than "
                            f"the limit of {msh['max_cells']:.3g}; use fewer cells per wavelength or a "
                            "smaller domain")
    warnings += _across_a_period(sim, spec, ports)
    if spec["run"]["time"] == "auto" and "resonances" not in spec and "modes" not in spec:
        allowed = min(time, (MOST_STEPS - 2) * sim.dt)
        if allowed < time:
            sim = sim.updated_copy(run_time=allowed)
        notes.append(f"run time: up to {allowed * 1e9:.4g} ns; the run stops earlier once the "
                     f"field has decayed to {spec['run']['shutoff']:g} of its peak" + (
                         f". Waves at {f_lo / 1e9:.3g} GHz would need {time * 1e9:.4g} ns to ring down, which "
                         f"is more than {MOST_STEPS:,} steps" if allowed < time else ""))
    sim = _deep_enough(sim, spec, f_lo, notes)
    if held is not None:
        _check_incident_box(held, meshing.domain_lines(sim), k)
    warnings += _loose_ends(sim, flat, spec, k)
    warnings += _unresolved(sim, [called(i) for i in order], spec["unit"], k)
    if msh["edge_correction"]:
        sim = _edges_of_films(sim)                           # from here on more bodies than were drawn
    if elements:
        sim = sim.updated_copy(lumped_elements=elements)
    asks = {}
    warnings += _mesh_advice(spec, [np.asarray(sim.grid.boundaries.to_dict[a]) for a in "xyz"], k,
                             gaps, crowded, sim.bounds, asks, refused)
    drive, feeds = _fed(spec["drive"])
    ports, moved, loose = _seated(sim, ports, spec["unit"], k, warnings)
    notes, warnings = notes + moved, warnings + loose
    if "resonances" in spec:
        sim = _struck(sim, ports, spec, k, (f_lo, f_hi), notes)
        ports = []                                           # part of the simulation from here on
    if ports:
        notes += _check_ports(sim, ports, drive if feeds else drive[0], pulse, k, spec["unit"], freqs,
                              feeds)
    if sim.num_time_steps > MOST_STEPS:
        raise SpecError(f"run.time: {sim.run_time * 1e9:.4g} ns are {sim.num_time_steps:,} steps of this mesh, and "
                        f"{MOST_STEPS:,} is the most. Make run.time shorter or the smallest cells larger")
    return Built(spec=given, sim=sim, ports=ports, drive=drive, feeds=feeds, freqs=freqs,
                 scale=k, notes=notes, warnings=warnings, far_fields=far_fields, mesh_asks=asks,
                 side_asks=side_asks)
