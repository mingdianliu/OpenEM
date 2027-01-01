# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""An HFSS design as plain records, whichever file it was read from.

A reader fills a :class:`Design` (:mod:`openem.migrate.pyaedt` reads scripts), and :mod:`openem.migrate.hfss`
turns it into a description. The records hold what the file says and nothing that was worked out: a length is
a number, which counts in the unit of the drawing, or a text with units and variables, as ``"-(a/2 + 3mm)"``.

The drawing is a list of :class:`Step` in their order. What the kinds of steps take in ``args``:

- bodies: ``box`` (origin, size), ``cylinder`` (origin, axis, radius, height), ``cone`` (origin, axis, bottom,
  top, height), ``sphere`` (origin, radius), ``torus`` (origin, axis, major, minor), ``region`` (pads: the six
  distances in the order x+, x-, y+, y-, z+, z-, from the box around everything else; ``percent``: they are
  hundredths of its size along their axis);
- sheets: ``rectangle`` (origin, axis across it, size along the two axes that follow that one in the order
  x, y, z, x), ``circle`` (origin, axis, radius), ``polygon`` (points);
- ``line`` (points), which has no area and only serves to guide the eye or an integration;
- ``strip`` (points, width, height, across): a line with a rectangular cross-section, ``height`` along the
  axis ``across`` and ``width`` at right angles to it and to the line. Without ``across`` the plane of the
  line says it, which for a straight line across z is taken to be that across z;
- ``copy`` (of): a second body like another one;
- changes: ``move`` (by), ``turn`` (axis, angle in degrees), ``mirror`` (at, normal), ``extrude`` (by),
  ``sweep`` (along: the points of a straight line that begins or ends at the sheet), ``thicken`` (by, both);
- ``unite``, ``subtract``, ``intersect`` (others, keep: whether the others stay as they are).

An axis is ``"x"``, ``"y"`` or ``"z"``."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Step:
    """One step of the drawing: its kind, the body that it makes or changes, and its settings. ``told`` names
    it in the report.

    ``faces`` holds the numbers that the file gives to faces which the step makes, each with what it says of
    the place: a side of a box (``"z+"``), ``"round"``, ``"start"`` or ``"end"`` of a cylinder, ``"sheet"`` of
    a rectangle or circle, the number of the same face on the original of a copy, or a point on the face,
    in the unit of the drawing."""
    kind: str
    body: str
    args: dict
    told: str
    faces: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Place:
    """A whole body, or one of its faces: the one through the point ``at``, the flat one at the end ``side``
    of the body, as ``"z+"``, or the one with the number ``face`` (:attr:`Step.faces`)."""
    body: str
    at: tuple | None = None
    side: str | None = None
    face: int | None = None


@dataclass
class Condition:
    """A boundary condition or a port on bodies and faces. The one that comes last counts where two meet.

    ``kind`` and what it takes in ``args``: ``perfect e``, ``perfect h``, ``radiation``;
    ``finite conductivity`` (material or conductivity, thickness); ``impedance`` (resistance, reactance);
    ``rlc`` (resistance, inductance, capacitance, parallel, line); ``lumped port`` (impedance, line) and
    ``wave port`` (modes, impedance, renormalize: whether the S-parameters refer to ``impedance``; where the
    file has them, shift: how far into the model its reference plane lies, and terminals: the names of the
    conductors between which the S-parameters count, in the place of modes). ``line``
    is an axis, as ``"z"``, or the two ends of a line, along which the voltage counts. A lumped port without
    a place is a wire along its ``line``."""
    kind: str
    name: str
    places: list
    args: dict
    told: str


@dataclass
class Setup:
    """A solution: the frequency at which its mesh is refined, or the lowest one of an eigenmode solution, and
    its sweeps as ``(lowest, highest, number of frequencies or None, step or None)``. ``lowest`` is the lowest
    one that it solves where a sweep begins at zero."""
    name: str
    frequency: object = None
    modes: object = None
    sweeps: list = field(default_factory=list)
    lowest: object = None


@dataclass
class Design:
    """``solution`` is ``"driven"`` or ``"eigenmode"``. ``materials`` holds those that the file defines:
    permittivity, loss_tangent, conductivity, permeability. ``made_of`` says the material of each body."""
    name: str = ""
    unit: str = "mm"
    solution: str = "driven"
    variables: dict = field(default_factory=dict)
    materials: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)
    made_of: dict = field(default_factory=dict)
    conditions: list = field(default_factory=list)
    setups: list = field(default_factory=list)
    metal_wins: bool = False                                 # "material override": metals win an overlap


def given(rows) -> dict:
    """The materials that a person gives, from rows such as ``FR408=3.7,0.012``: a name, its relative
    permittivity and, if it has one, its loss tangent."""
    out = {}
    for row in rows:
        name, _, values = row.partition("=")
        try:
            numbers = [float(v) for v in values.split(",")]
        except ValueError:
            numbers = []
        if not name.strip() or len(numbers) not in (1, 2):
            raise ValueError("a material is NAME=PERMITTIVITY or NAME=PERMITTIVITY,LOSS_TANGENT, "
                             f"not {row!r}")
        out[name.strip()] = dict(zip(("permittivity", "loss_tangent"), numbers))
    return out
