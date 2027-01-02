# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Films of metal that leave the domain, and the sides that can hold them.

A film of free charges (a metal at optical frequencies) carries two waves that are bound to its surfaces. The
upper one of a thin film falls in frequency with its wave number, so its energy runs against its crests. A
perfectly matched layer tells in from out by the crests, so it feeds such a wave instead of absorbing it
(E. Becache, S. Fauqueux, P. Joly, J. Comput. Phys. 188, 399 (2003)). Where the metal takes less from the wave
than the layer gives, it grows. A layer with a loss that sets in slowly (:class:`openem.em.Absorber`) takes up
both kinds.

Only thin films have it. The pull between the two faces falls as ``exp(-k d)`` with the thickness ``d``, and
what the speed of light takes off the frequency as ``1 / k^2``, so above a certain thickness, in units of the
depth ``c / w_p`` to which the field enters, the upper wave rises all the way. For free charges alone that is
1.45 such depths in free space, 1.25 in a medium with a permittivity of 2.25 and 1.05 in one with 12, from the
dispersion relation of the film without loss."""

from __future__ import annotations

import cmath
import math

import numpy as np

from openem.cpml import C_0
from openem.units import UM

#: A film thinner than this many skin depths can carry a wave that grows in a perfectly matched layer.
THIN = 1.5
#: So can a crystal whose permittivities differ by this share or more: lithium niobate, with 4 %, was quiet
#: for a million steps, and 6 / 4 / 5 was not.
UNEVEN = 0.1


def skin_depth(permittivity: complex, freq: float) -> float:
    """The depth in um at which the field in a medium has fallen to 1/e at ``freq`` in Hz."""
    return C_0 / UM / (2 * math.pi * freq * abs(cmath.sqrt(permittivity).imag))


def cuts(outlines: list, axis: int, level: float) -> list:
    """Where the line at ``level`` of an axis runs inside a flat shape, given by its outline and those of
    its holes, each an array of points ``(n, 2)``: ``[(from, to, slant)]`` along the other axis. What is
    between two parallel sides is ``slant`` times as thick as the cut through it is long."""
    found = []
    for p in map(np.asarray, outlines):
        q = np.roll(p, -1, axis=0)
        over = (p[:, axis] > level) != (q[:, axis] > level)
        p, way = p[over], (q - p)[over]
        at = p[:, 1 - axis] + (level - p[:, axis]) / way[:, axis] * way[:, 1 - axis]
        found += zip(at.tolist(), (np.abs(way[:, axis]) / np.hypot(*way.T)).tolist())
    found.sort()
    return [(a, b, min(s, t)) for (a, s), (b, t) in zip(found[::2], found[1::2])]


def thickness(boxes: list, low, high, axis: int, side: int, walls: tuple = (),
              slants: list | None = None) -> dict:
    """How thick what leaves a domain through one of its sides is there.

    Args:
        boxes: ``(lower corner, upper corner)`` of each body of the film's kind.
        low, high: The corners of the domain.
        axis, side: The side: 0 or 1 for the low or the high end of an axis.
        walls: The ``(axis, side)`` with a conducting or magnetic wall. A film on one goes on behind it as its
            own image.
        slants: For each body how much thinner it is along each axis than its box there, 1 for one that meets
            the side straight on.

    Returns:
        ``{number of the body: thickness}`` of those that reach the side and are thinner than the domain.
        Bodies that touch count as one."""
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    near = 1e-6 * float(np.max(high - low))
    there = [i for i, (a, b) in enumerate(boxes)
             if (a[axis] <= low[axis] + near if side == 0 else b[axis] >= high[axis] - near)]
    out = {}
    for across in {0, 1, 2} - {axis}:
        third = 3 - axis - across
        for i in there:
            a, b = (float(corner[across]) for corner in boxes[i])
            grown = True
            while grown:                         # with every body that touches what there is so far
                grown = False
                for p, q in (boxes[j] for j in there):
                    beside = min(q[third], boxes[i][1][third]) - max(p[third], boxes[i][0][third]) > near
                    if beside and p[across] <= b + near and q[across] >= a - near \
                            and (p[across] < a - near or q[across] > b + near):
                        a, b, grown = min(a, float(p[across])), max(b, float(q[across])), True
            on = [a <= low[across] + near, b >= high[across] - near]
            if all(on) or any(on[s] and (across, s) not in walls for s in (0, 1)):
                continue                         # no film across this axis: it fills the domain or leaves it
            wide = (b - a) * (2 if any(on) else 1) * (slants[i][across] if slants else 1)
            out[i] = min(out.get(i, math.inf), wide)
    return out
