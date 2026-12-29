# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Simulation descriptions of examples that come with another solver, in millimetres.

The tutorials of openEMS (T. Liebig, https://www.openems.de), whose scripts are installed with it
in ``share/openEMS/python/Tutorials``. The dimensions are those of the scripts:

- :func:`patch`, ``Simple_Patch_Antenna.py``: a patch on a small board, fed through the board;
- :func:`notch_filter`, ``MSL_NotchFilter.py``: a microstrip line with an open stub;
- :func:`transition`, ``StripLine2MSL.py``: a stripline that goes through a via to a microstrip
  line on the other side of one of its planes;
- :func:`horn`, ``Horn_Antenna.py``: a pyramidal horn, fed by a pin in its waveguide;
- :func:`monopole`, ``RadarUWBTutorial.py``: a planar monopole on a board, fed by a microstrip
  line over a ground plane that ends below it;
- :func:`sphere`, ``RCS_Sphere.py``: a conducting sphere in a plane wave, whose radar
  cross-section the Mie series gives exactly (:func:`sphere_rcs`).

What differs from the scripts is the port. openEMS has ports made for a line, which launch the
wave of the line and take the voltage and the current at a plane further along it; the
descriptions here end each line in a lumped port at that plane (:func:`notch_filter`,
:func:`transition`). The absorber is a PML on every open side, where the scripts use a simpler
one on some.

:func:`reference` runs a script as it is installed, so that the numbers of the tutorial itself
can be set beside those of the description.
"""

from __future__ import annotations

import math
import pathlib

EPS0 = 8.8541878128e-12
BIG = 1000.0          # mm; larger than any domain here, for a board that fills it


def _loss(permittivity: float, tangent: float = 1e-3, at_hz: float = 2.45e9) -> float:
    """The conductivity, in S/m, that the scripts give a board: its loss tangent at one
    frequency."""
    return tangent * 2 * math.pi * at_hz * EPS0 * permittivity


def patch(cells_per_wavelength: int = 20, cells_h: int = 4, edge_correction: bool = True,
          far=(2.30, 2.35, 2.40, 2.45, 2.50, 2.55, 2.60, 2.65)) -> dict:
    """The patch antenna of ``Simple_Patch_Antenna.py``: 32 x 40 mm on a board of 60 x 60 x
    1.524 mm with a permittivity of 3.38, over a ground plane as large as the board, fed by a
    50 ohm port through the board 6 mm from the centre along the resonant side.

    ``far`` lists the frequencies, in GHz, of the far field; the script takes the far field at
    the frequency of the lowest reflection, which is not known before the run.
    """
    h = 1.524
    return {
        "title": "Patch antenna (openEMS tutorial Simple_Patch_Antenna)",
        "unit": "mm",
        "frequency": {"min": 1, "max": 3, "unit": "GHz", "points": 401},
        "materials": {"board": {"permittivity": 3.38, "conductivity": _loss(3.38)}},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, h / 2], "size": [60, 60, h],
             "material": "board"},
            {"name": "ground", "shape": "box", "center": [0, 0, 0], "size": [60, 60, 0],
             "material": "pec"},
            {"name": "patch", "shape": "box", "center": [0, 0, h], "size": [32, 40, 0],
             "material": "pec"},
        ],
        "ports": [{"name": "feed", "center": [-6, 0, h / 2], "size": [0, 0, h],
                   "voltage_axis": "z", "impedance": 50}],
        "monitors": [{"name": "pattern", "type": "far_field", "frequencies": list(far)}],
        # the air box of the script: 200 x 200 x 150 mm, a third of the height under the board
        "domain": {"center": [0, 0, 25], "size": [200, 200, 150]},
        "mesh": {"cells_per_wavelength": cells_per_wavelength, "edge_correction": edge_correction,
                 "min_cells": {"board": [0, 0, cells_h]}},
    }


def notch_filter(cells_per_wavelength: int = 50, cells_w: int = 6, cells_h: int = 4,
                 edge_correction: bool = True, points: int = 691) -> dict:
    """The notch filter of ``MSL_NotchFilter.py``: a 0.6 mm line on 0.254 mm of permittivity
    3.66 with an open stub 12 mm long and as wide as the line.

    The script lets the line run 50 mm to either side into the absorber and takes the waves a
    third of that length from each end. The two ports here are at those planes, 33.33 mm from
    the stub.
    """
    h, w, stub = 0.254, 0.6, 12.0
    reach = 100.0 / 3.0
    return {
        "title": "Microstrip notch filter (openEMS tutorial MSL_NotchFilter)",
        "unit": "mm",
        "frequency": {"min": 0.1, "max": 7, "unit": "GHz", "points": points},
        "materials": {"board": {"permittivity": 3.66}},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, h / 2], "size": [BIG, BIG, h],
             "material": "board"},
            {"name": "line", "shape": "box", "center": [0, 0, h], "size": [2 * reach, w, 0],
             "material": "pec"},
            {"name": "stub", "shape": "box", "center": [0, w / 2 + stub / 2, h],
             "size": [w, stub, 0], "material": "pec"},
        ],
        "ports": [{"name": n, "center": [x, 0, h / 2], "size": [0, w, h], "voltage_axis": "z",
                   "impedance": 50} for n, x in (("1", -reach), ("2", reach))],
        "drive": "1",
        # across the line the box of the script: 15 line widths to one side, as much beyond
        # the end of the stub to the other, 3 mm high
        "domain": {"center": [0, stub / 2, 1.5], "size": [2 * reach + 10, 30 * w + stub, 3.0]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": {"cells_per_wavelength": cells_per_wavelength, "edge_correction": edge_correction,
                 "min_cells": {"board": [0, 0, cells_h], "line": [0, cells_w, 0],
                               "stub": [cells_w, 0, 0]}},
    }


def transition(cells_per_wavelength: int = 60, cells_w: int = 8, cells_h: int = 4,
               cells_via: int = 24, edge_correction: bool = True, points: int = 496) -> dict:
    """The transition of ``StripLine2MSL.py``: a 0.5 mm stripline between two planes 1.024 mm
    apart, a via of 0.5 mm through a hole of 1.25 mm in the upper plane, and a 0.5 mm
    microstrip line on 0.254 mm above that plane, all in a board of permittivity 3.66 with a
    loss tangent of 0.001 at 2.45 GHz. The lower plane is the conducting wall under the model.

    The script takes the waves 10 mm from the via on either side; the ports here are at those
    planes. A stripline has a plane on each side, so its end takes two ports, ``1a`` from the
    lower plane to the strip and ``1b`` from the strip to the upper plane, of 100 ohms each.
    Driven with opposite signs, as their voltages count along +z, the two are the 50 ohm port
    of the stripline; driven alike they launch a wave between the two planes
    (:func:`stripline_port`).
    """
    hs, hm = 0.512, 0.254
    w, via, hole, reach = 0.5, 0.5, 1.25, 10.0
    eps = 3.66
    top = hs + hm
    around = 1.5
    sheet = {"shape": "box", "material": "pec"}
    return {
        "title": "Stripline to microstrip transition (openEMS tutorial StripLine2MSL)",
        "unit": "mm",
        "frequency": {"min": 0.1, "max": 10, "unit": "GHz", "points": points},
        "materials": {"board": {"permittivity": eps, "conductivity": _loss(eps)}},
        "objects": [
            {"name": "lower", "shape": "box", "center": [0, 0, -hs / 2], "size": [BIG, BIG, hs],
             "material": "board"},
            {"name": "upper", "shape": "box", "center": [0, 0, hs / 2], "size": [BIG, BIG, hs],
             "material": "board"},
            {"name": "cover", "shape": "box", "center": [0, 0, hs + hm / 2],
             "size": [BIG, BIG, hm], "material": "board"},
            # the board again, around the via: it changes nothing but can be given cells
            {"name": "around_via", "shape": "box", "center": [0, 0, 0.5 * (top - hs)],
             "size": [around, around, top + hs], "material": "board"},
            {"name": "plane", **sheet, "center": [0, 0, hs], "size": [BIG, BIG, 0]},
            # and once more as a cylinder that reaches through the plane: the hole in it
            {"name": "hole", "shape": "cylinder", "center": [0, 0, top / 2], "radius": hole / 2,
             "length": top, "axis": "z", "material": "board"},
            {"name": "strip", **sheet, "center": [-reach / 2, 0, 0], "size": [reach, w, 0]},
            {"name": "msl", **sheet, "center": [reach / 2, 0, top], "size": [reach, w, 0]},
            {"name": "via", "shape": "cylinder", "center": [0, 0, top / 2], "radius": via / 2,
             "length": top, "axis": "z", "material": "pec"},
        ],
        "ports": [
            {"name": "1a", "center": [-reach, 0, -hs / 2], "size": [0, w, hs],
             "voltage_axis": "z", "impedance": 100},
            {"name": "1b", "center": [-reach, 0, hs / 2], "size": [0, w, hs],
             "voltage_axis": "z", "impedance": 100},
            {"name": "2", "center": [reach, 0, hs + hm / 2], "size": [0, w, hm],
             "voltage_axis": "z", "impedance": 50},
        ],
        "drive": ["1a", "1b"],
        # across the lines the box of the script: 10 mm wide, 4 mm of air above the planes
        "domain": {"center": [0, 0, 0.5 * (2 * hs + 4.0 - hs)],
                   "size": [2 * reach + 8, 10.0, 3 * hs + 4.0]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": {"cells_per_wavelength": cells_per_wavelength, "edge_correction": edge_correction,
                 "min_cells": {"lower": [0, 0, cells_h], "upper": [0, 0, cells_h],
                               "cover": [0, 0, cells_h], "strip": [0, cells_w, 0],
                               "msl": [0, cells_w, 0], "around_via": [cells_via, cells_via, 0]}},
    }


def stripline_port(data, pair=("1a", "1b"), other: str = "2") -> dict:
    """Reflection and transmission of the stripline port of :func:`transition`, from the
    S-parameters ``data`` (an :class:`openem.rf.PortData`) of the run with both ports of
    ``pair`` driven in turn.

    The two ports of ``pair`` have the same impedance and count their voltages along +z, so the
    wave of the stripline, whose strip is at one potential against both planes, is their
    difference: with ``c = (a - b) / sqrt(2)`` the wave of the stripline in 50 ohms and
    ``d = (a + b) / sqrt(2)`` the wave between the planes, the change of waves is unitary. Both
    ports end in their own impedance, so ``d`` ends matched as well, and the entries of ``c``
    are the S-parameters of the stripline port.

    Returns:
        ``{"11": ..., "21": ..., "plane": ...}``: the reflection at the stripline port, the
        transmission to ``other``, and what comes back at the same end as a wave between the
        planes.
    """
    a, b = pair
    s = data.s_param
    return {"11": 0.5 * (s(a, a) - s(a, b) - s(b, a) + s(b, b)),
            "21": (s(other, a) - s(other, b)) / math.sqrt(2.0),
            "plane": 0.5 * (s(a, a) - s(a, b) + s(b, a) - s(b, b))}


def horn(cells_per_wavelength: int = 20, cells_pin: int = 2, far=(12.5, 15.0, 17.5)) -> dict:
    """The horn of ``Horn_Antenna.py``: a waveguide of 20 x 10 mm, 50 mm long and closed at
    its back, that opens into a pyramid with walls 50 mm long, 20 degrees from the axis. A pin
    of 1 x 1 mm stands on the broad wall a quarter of the guided wavelength at 15 GHz from the
    back and reaches 5.5 mm into the guide; its lowest millimetre is the 50 ohm port.

    The walls are 2 mm thick; those of the pyramid are 2 mm across the axis, so that their
    outer faces start on those of the guide, where the plates of the script are 2 mm along
    their own normal. Each wall of the pyramid is a slab across the whole width of the horn;
    what reaches beyond the neighbouring wall is taken away again by a piece of air listed
    after the slabs.
    """
    a, b, t, feed, plate = 20.0, 10.0, 2.0, 50.0, 50.0
    angle = math.radians(20.0)
    pin, pin_length, gap = 1.0, 0.55 * b, 1.0
    cutoff = 299_792_458.0 / (2 * a * 1e-3)
    guided = 299_792_458.0 / 15e9 * 1e3 / math.sqrt(1 - (cutoff / 15e9) ** 2)
    z_pin = -feed + guided / 4
    length = plate * math.cos(angle)                # the plates are 50 mm long, tilted
    grow = plate * math.sin(angle)
    th = t                                          # thickness of a wall across the axis
    ax0, ay0, ax1, ay1 = a / 2, b / 2, a / 2 + grow, b / 2 + grow
    wide, tall = ax1 + th, ay1 + th

    def box(name, lo, hi, material="pec"):
        return {"name": name, "shape": "box", "material": material,
                "center": [0.5 * (p + q) for p, q in zip(lo, hi)],
                "size": [q - p for p, q in zip(lo, hi)]}

    def slab(name, axis, inner0, inner1, sign, extent):
        """A tilted wall: its section in the plane across ``axis``, [u, z] points."""
        pts = [[inner0, 0], [inner0 + th, 0], [inner1 + th, length], [inner1, length]]
        return {"name": name, "shape": "polygon", "axis": axis, "range": [-extent, extent],
                "vertices": [[sign * u, z] for u, z in pts], "material": "pec"}

    def beyond(name, axis, outer0, outer1, sign, extent):
        """The air outside a tilted wall, up to the largest width of the horn."""
        pts = [[outer0, 0], [outer1, 0], [outer1, length]]
        return {"name": name, "shape": "polygon", "axis": axis, "range": [-extent, extent],
                "vertices": [[sign * u, z] for u, z in pts], "material": "air"}

    walls = [
        box("left", [-ax0 - t, -ay0, -feed], [-ax0, ay0, 0]),
        box("right", [ax0, -ay0, -feed], [ax0 + t, ay0, 0]),
        box("upper", [-ax0 - t, ay0, -feed], [ax0 + t, ay0 + t, 0]),
        box("lower", [-ax0 - t, -ay0 - t, -feed], [ax0 + t, -ay0, 0]),
        box("back", [-ax0 - t, -ay0 - t, -feed - t], [ax0 + t, ay0 + t, -feed]),
    ]
    flare = [
        slab("flare_upper", "x", ay0, ay1, 1, wide), slab("flare_lower", "x", ay0, ay1, -1, wide),
        slab("flare_right", "y", ax0, ax1, 1, tall), slab("flare_left", "y", ax0, ax1, -1, tall),
        beyond("beyond_upper", "x", ay0 + th, tall, 1, wide),
        beyond("beyond_lower", "x", ay0 + th, tall, -1, wide),
        beyond("beyond_right", "y", ax0 + th, wide, 1, tall),
        beyond("beyond_left", "y", ax0 + th, wide, -1, tall),
    ]
    post = box("pin", [-pin / 2, -ay0 + gap, z_pin - pin / 2],
               [pin / 2, -ay0 + pin_length, z_pin + pin / 2])
    return {
        "title": "Pyramidal horn with a pin feed (openEMS tutorial Horn_Antenna)",
        "unit": "mm",
        "frequency": {"min": 10, "max": 20, "unit": "GHz", "points": 401},
        "objects": walls + flare + [post],
        "ports": [{"name": "feed", "center": [0, -ay0 + gap / 2, z_pin], "size": [pin, gap, pin],
                   "voltage_axis": "y", "impedance": 50}],
        "monitors": [{"name": "pattern", "type": "far_field", "frequencies": list(far)}],
        "domain": {"padding": 10.0},               # half a wavelength at 15 GHz
        "mesh": {"cells_per_wavelength": cells_per_wavelength,
                 "min_cells": {"pin": [cells_pin, 0, cells_pin]}},
    }


def monopole(cells_per_wavelength: int = 20, cells_h: int = 3, cells_w: int = 6,
             cells_l: int = 50, far=(3.5, 4.0, 4.5)) -> dict:
    """The planar monopole of ``RadarUWBTutorial.py``: a patch of 14 x 14 mm on a board of
    32 x 34 x 0.707 mm with a permittivity of 4, fed by a microstrip line 2.3 mm wide over a
    ground plane that covers the 16 mm of the board under the line and ends 0.62 mm before the
    patch. The 50 ohm port is across the line where it reaches the edge of the board.

    The script is about the pulse the antenna sends out, its delay and its fidelity around the
    antenna. What is set beside it here is the reflection over the band of that pulse (channel
    4 of the script, 4 GHz with 1.27 GHz to either side) and the gain at its centre.

    The match of this antenna is set by the 0.62 mm between the end of the ground plane and
    the patch, two edges in two planes. ``cells_l`` cells along the line make the cells there
    small enough for both edges to act where they are drawn (a third of a millimetre: the
    number the builder asks for when it is given fewer). ``far`` lists the frequencies, in
    GHz, of the far field.
    """
    h, gap, side, w = 0.707, 0.62, 14.0, 2.3
    f0, fc = 4.0, 0.5 / 0.3925
    return {
        "title": "Planar monopole on a board (openEMS tutorial RadarUWBTutorial)",
        "unit": "mm",
        "frequency": {"min": f0 - fc, "max": f0 + fc, "unit": "GHz", "points": 200},
        "materials": {"board": {"permittivity": 4.0}},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 1, -h / 2], "size": [32, 34, h],
             "material": "board"},
            {"name": "ground", "shape": "box", "center": [0, -8, -h], "size": [32, 16, 0],
             "material": "pec"},
            {"name": "line", "shape": "box", "center": [0, (gap - 16) / 2, 0],
             "size": [w, 16 + gap, 0], "material": "pec"},
            {"name": "patch", "shape": "box", "center": [0, gap + side / 2, 0],
             "size": [side, side, 0], "material": "pec"},
        ],
        # the script puts the port on the first mesh line inside the line, 0.12 mm from its end
        "ports": [{"name": "feed", "center": [0, -15.88, -h / 2], "size": [w, 0, h],
                   "voltage_axis": "z", "impedance": 50}],
        "monitors": [{"name": "pattern", "type": "far_field", "frequencies": list(far)}],
        # the air box of the script: 120 x 125 x 91 mm
        "domain": {"center": [0, 2.5, -0.5], "size": [120, 125, 91]},
        "mesh": {"cells_per_wavelength": cells_per_wavelength,
                 "min_cells": {"board": [0, 0, cells_h], "line": [cells_w, cells_l, 0]}},
    }


SPHERE_RADIUS = 200.0     # mm
SPHERE_BOX = 750.0        # mm; side of the box inside which the script has the incident wave


def sphere(cells_per_wavelength: int = 20, points: int = 96) -> dict:
    """The sphere of ``RCS_Sphere.py``: a perfect conductor of radius 200 mm in a plane wave
    that travels along +x with its electric field along z, from 50 MHz to 1 GHz, in a box of
    1.2 m. The circumference is 0.2 to 4.2 wavelengths.

    The plane wave of a description fills the cross-section of the domain, which suits a
    periodic structure. For one object in open space the case puts a box of
    :data:`SPHERE_BOX` in its place that holds the incident wave inside (a total-field /
    scattered-field source), as the script does, and takes the far field of what leaves it.
    """
    return {
        "title": "Conducting sphere in a plane wave (openEMS tutorial RCS_Sphere)",
        "unit": "mm",
        "frequency": {"min": 50, "max": 1000, "unit": "MHz", "points": points},
        "objects": [{"name": "sphere", "shape": "sphere", "center": [0, 0, 0],
                     "radius": SPHERE_RADIUS, "material": "pec"}],
        "sources": [{"type": "plane_wave", "axis": "x", "direction": "+",
                     "position": -SPHERE_BOX / 2, "polarization": "z"}],
        "domain": {"center": [0, 0, 0], "size": [1200, 1200, 1200]},
        "mesh": {"cells_per_wavelength": cells_per_wavelength},
    }


def sphere_rcs(circumference: float, theta, phi):
    """Radar cross-section of a perfectly conducting sphere over the area of its shadow,
    ``sigma / (pi a^2)``, from the Mie series.

    Args:
        circumference: ``k a``, the circumference of the sphere in wavelengths times 2 pi.
        theta, phi: Directions of observation in radians, of one shape, for a wave that
            travels along +x with its electric field along z; ``theta`` is measured from +z
            and ``phi`` from +x towards +y. The backward direction is ``(pi / 2, pi)``.

    The coefficients are those of a sphere of infinite refractive index (Bohren and Huffman,
    Absorption and Scattering of Light by Small Particles, 1983, section 4.4 with the limit of
    section 8.4): ``a_n = psi_n'(x) / xi_n'(x)`` and ``b_n = psi_n(x) / xi_n(x)``.
    """
    import numpy as np
    from scipy.special import spherical_jn, spherical_yn

    x = float(circumference)
    theta, phi = np.broadcast_arrays(np.asarray(theta, dtype=float), np.asarray(phi, dtype=float))
    orders = np.arange(1, int(x + 4.0 * x ** (1.0 / 3.0) + 12.0))
    j, y = spherical_jn(orders, x), spherical_yn(orders, x)
    dj, dy = spherical_jn(orders, x, True), spherical_yn(orders, x, True)
    a = (j + x * dj) / ((j + 1j * y) + x * (dj + 1j * dy))
    b = j / (j + 1j * y)
    mu = np.sin(theta) * np.cos(phi)       # cosine of the angle from the forward direction
    s1, s2 = np.zeros(mu.shape, dtype=complex), np.zeros(mu.shape, dtype=complex)
    before, pi_n = np.zeros(mu.shape), np.ones(mu.shape)
    for n, an, bn in zip(orders, a, b):
        tau = n * mu * pi_n - (n + 1) * before
        weight = (2 * n + 1) / (n * (n + 1))
        s1 += weight * (an * pi_n + bn * tau)
        s2 += weight * (an * tau + bn * pi_n)
        before, pi_n = pi_n, ((2 * n + 1) * mu * pi_n - (n + 1) * before) / n
    # the part of the incident field across the plane of scattering goes with S1, the part in
    # it with S2; in the forward and the backward direction every plane through x serves
    across, within = (np.sin(theta) * np.sin(phi)) ** 2, np.cos(theta) ** 2
    total = across + within
    share = np.where(total > 1e-24, across / np.maximum(total, 1e-24), 1.0)
    return 4.0 / x ** 2 * (share * np.abs(s1) ** 2 + (1.0 - share) * np.abs(s2) ** 2)


def aperture_gain(frequency_hz: float) -> float:
    """Gain, a plain ratio, of the aperture of :func:`horn` lit evenly: 4 pi A / wavelength^2."""
    grow = 50.0 * math.sin(math.radians(20.0))
    area = (20.0 + 2 * grow) * (10.0 + 2 * grow) * 1e-6
    return 4 * math.pi * area / (299_792_458.0 / frequency_hz) ** 2


# ----------------------------------------------------------------------------------------------
# the scripts themselves: needs openEMS
# ----------------------------------------------------------------------------------------------

SCRIPTS = {"patch": "Simple_Patch_Antenna.py", "notch_filter": "MSL_NotchFilter.py",
           "transition": "StripLine2MSL.py", "horn": "Horn_Antenna.py",
           "sphere": "RCS_Sphere.py", "monopole": "RadarUWBTutorial.py"}


def run_script(script, folder, threads: int = 8) -> dict:
    """Run a tutorial script of openEMS as it is installed and return the names it defines.

    The script is not changed. It writes under the temporary folder, which is ``folder`` while
    it runs; its plots go nowhere; the viewer that some scripts open is not started; and its
    run takes ``threads`` threads.
    """
    import os
    import runpy
    import tempfile

    import matplotlib
    matplotlib.use("Agg")
    import openEMS as package

    folder = pathlib.Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    solver = package.openEMS

    class Limited(solver):
        def Run(self, *args, **kwargs):
            kwargs.setdefault("numThreads", threads)
            return super().Run(*args, **kwargs)

    system, here = os.system, os.getcwd()
    package.openEMS, os.system, tempfile.tempdir = Limited, (lambda command: 0), str(folder)
    try:
        return runpy.run_path(str(script), run_name="__main__")
    finally:
        package.openEMS, os.system, tempfile.tempdir = solver, system, None
        os.chdir(here)


def reference(which: str, scripts, folder, threads: int = 8) -> dict:
    """The numbers and curves of the tutorial ``which`` from its own script, run by openEMS.

    Args:
        scripts: The folder of the tutorial scripts, ``share/openEMS/python/Tutorials`` of an
            installation of openEMS.

    Returns:
        ``{"freq", "s11", ...}`` with numpy arrays for the curves and plain numbers otherwise;
        ``s21`` for the two lines, ``z`` (the input impedance) and the directivity for the two
        antennas. The scripts use ``exp(+j w t)`` like OpenEM's port data. For the sphere:
        the radar cross-section over the area of its shadow, backward at ``freq`` and, at
        ``cut_hz``, around the sphere in the plane across the electric field. For the
        monopole: the reflection, the directivity and the realized gain at the centre of
        the pulse, and its delay (in seconds) and fidelity around the antenna.
    """
    import numpy as np

    names = run_script(pathlib.Path(scripts) / SCRIPTS[which], folder, threads)
    if which == "monopole":
        far, k = names["res"], int(names["f_idx"])
        return {"freq": np.asarray(names["freq"], dtype=float), "s11": np.asarray(names["s11"]),
                "far_field_hz": float(far.freq[k]),
                "directivity_dbi": float(10 * np.log10(far.Dmax[k])),
                "realized_gain_dbi": float(10 * np.log10(names["gain"])),
                "theta_deg": np.asarray(names["theta"], dtype=float),
                "delay_s": np.asarray(names["delay"], dtype=float)[:, 0],
                "fidelity": np.asarray(names["fidelity"], dtype=float)[:, 0]}
    if which == "sphere":
        shadow = math.pi * (SPHERE_RADIUS * 1e-3) ** 2
        return {"freq": np.asarray(names["freq"], dtype=float),
                "backward": np.asarray(names["back_scat"], dtype=float) / shadow,
                "cut_hz": float(names["f0"]), "cut_phi_deg": np.arange(-180.0, 180.1, 2.0),
                "cut": np.asarray(names["RCS"][0], dtype=float) / shadow}
    out = {"freq": np.asarray(names["freq" if which == "horn" else "f"], dtype=float),
           "s11": np.asarray(names["s11"])}
    if which in ("notch_filter", "transition"):
        out["s21"] = np.asarray(names["s21"])
        return out
    out["z"] = np.asarray(names["Zin"])
    far = names.get("nf2ff_res")
    if far is not None:
        out["far_field_hz"] = float(names["f_res"] if which == "patch" else names["f0"])
        out["directivity_dbi"] = float(10 * np.log10(far.Dmax[0]))
        out["radiated_power_w"] = float(far.Prad[0])
        # the cuts of the script: theta from -180 to 178 degrees at phi = 0 and 90 degrees
        level = np.asarray(far.E_norm[0]) / np.max(far.E_norm[0])
        out["theta_deg"] = np.asarray(names["theta"], dtype=float)
        out["cut_dbi"] = 20 * np.log10(np.maximum(level, 1e-12)) + out["directivity_dbi"]
    return out
