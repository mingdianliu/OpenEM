# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Simulation descriptions of microwave examples that another solver publishes.

The example library of Tidy3D (Flexcompute) shows each of these with a second result beside
its own: that of a commercial finite-element solver for the first three, the figures of the
paper for the last two. The descriptions here take the dimensions and materials from the
pages and nothing else: they are written anew for OpenEM, and no run of Tidy3D is involved.
What is set beside OpenEM's result is what the page reports.

- :func:`edge_fed_patch`, "Edge feed patch antenna benchmark"
  (https://docs.flexcompute.com/projects/tidy3d/en/v2.10.0/notebooks/EdgeFeedPatchAntennaBenchmark.html):
  a slotted patch for 35.3 GHz on a thin board, fed from the edge of the board. The antenna is
  the element of J. Khan et al., "Design of a millimeter-wave MIMO antenna array for 5G
  communication terminals", Sensors 22(7), 2768, 2022.
- :func:`coupled_line_filter`, "Designing and optimizing a coupled line bandpass filter"
  (https://docs.flexcompute.com/projects/tidy3d/en/v2.10.0/notebooks/CoupledLineBandpassFilter.html):
  a bandpass filter for 6 GHz of four sections of coupled microstrip lines, in the dimensions of
  R. Taoufik, N. A. Touhami and M. Agoutane, "Designing a microstrip coupled line bandpass
  filter", Int. J. Eng. Technol. 2(4), 266, 2013, and in the dimensions the page arrives at.
- :func:`hybrid_filter`, "Hybrid microstrip/co-planar waveguide bandpass filter"
  (https://docs.flexcompute.com/projects/tidy3d/en/v2.10.0/notebooks/HybridMicrostripCPWBandpassFilter.html):
  the filter for 3.1 to 10.6 GHz of H. Wang, L. Zhu and W. Menzel, "Ultra-wideband bandpass
  filter with hybrid microstrip/CPW structure", IEEE Microw. Wireless Compon. Lett. 15(12),
  844-846, 2005: two microstrip lines that couple through the board to a resonator in an
  opening of the ground plane.
- :func:`circular_patch`, "Circularly polarized patch antenna with parasitic strips"
  (https://docs.flexcompute.com/projects/tidy3d/en/v2.10.0/notebooks/CircularlyPolarizedPatchAntenna.html):
  the antenna for 2.2 to 3 GHz of J. Wu, Y. Yin, Z. Wang and R. Lian, "Broadband circularly
  polarized patch antenna with parasitic strips", IEEE Antennas Wireless Propag. Lett. 14,
  559-562, 2015: a patch with two corners cut off and four strips around it, on a board held
  14 mm above a ground plane and fed through a pin.
- :func:`via_fence_line`, "Grounded co-planar waveguide with via fence"
  (https://docs.flexcompute.com/projects/tidy3d/en/v2.10.0/notebooks/GroundedCPWViaFence.html):
  6 mm of coplanar line over a ground plane, after A. Sain and K. L. Melde, "Impact of ground
  via placement in grounded coplanar waveguide interconnects", IEEE Trans. Compon. Packag.
  Manuf. Technol. 6(1), 136-144, 2016: without vias, where the side grounds resonate above
  40 GHz; with a row of vias along each gap; and the board that the paper measured.
"""

from __future__ import annotations

import math

BIG = 1000.0          # mm; larger than any domain here, for a board that fills it

#: The sections of the coupled-line filter, in mm: the widths of the strips, the lengths of the
#: sections and the gaps between the two strips of each. "published" is the filter of Taoufik et
#: al., "optimized" what the page finds for the even- and odd-mode impedances of that paper.
FILTER_SECTIONS = {
    "published": {"widths": (1.4, 2.4, 2.4, 1.4), "lengths": (6.0, 6.0, 6.0, 6.0),
                  "gaps": (0.2, 0.2, 0.2, 0.2)},
    "optimized": {"widths": (1.41612799, 2.39856519, 2.39856519, 1.41612799),
                  "lengths": (6.60907321, 6.39916412, 6.39916412, 6.60907321),
                  "gaps": (0.13409209, 0.38633752, 0.38633752, 0.13409209)},
}

#: What the page of each example reports, to set beside OpenEM's result.
PUBLISHED = {
    "coupled_line_filter": {
        # in the words of the page: the optimized filter is centred at 6 GHz, and the return
        # loss around the centre went from about 15 dB to about 30 dB
        "published": {"return_loss_db": 15.0},
        "optimized": {"centre_hz": 6e9, "return_loss_db": 30.0},
    },
    "hybrid_filter": {
        # in the words of the page: the highest reflection in the band of 3.1 to 10.6 GHz is
        # about -10 dB and the group delay there is between 0.3 and 0.6 ns
        "band_hz": [3.1e9, 10.6e9], "s11_max_db": -10.0, "group_delay_ns": [0.3, 0.6],
        # read from the plot of the page, which has the curve of a commercial finite-element
        # solver on top of its own: the five frequencies without reflection, to 0.05 GHz
        "reflection_zeros_hz": [3.7e9, 5.1e9, 7.25e9, 9.05e9, 10.5e9],
    },
    "edge_fed_patch": {
        "far_field_hz": 35.3e9,
        # the main lobe in the plane phi = 0, for the two solvers of the page: its direction
        # from the z axis, the gain there as a plain ratio and the half-power beamwidth
        "rf_solver": {"lobe_deg": 0.0, "gain": 4.7, "beamwidth_deg": 84.0},
        "finite_elements": {"lobe_deg": 0.0, "gain": 4.8, "beamwidth_deg": 83.0},
    },
    "circular_patch": {
        "centre_hz": 2.6e9,
        # in the words of the page: the direction of the main lobe of the right-handed part at
        # 2.6 GHz, from the z axis towards +x and towards +y (the paper has 5 and -10 degrees)
        "lobe_xz_deg": 5.4, "lobe_yz_deg": -10.8,
        # read from the plots of the page, to 0.02 GHz and 0.1 dB or so: the reflection is
        # below -10 dB over the whole band, with one dip; the axial ratio towards z has two
        # minima with a hump between them and is below 3 dB from 2.36 to 2.92 GHz; the gain of
        # the right-handed part towards z lies between 7.8 and 8.7 dBi
        "s11_dip": [2.42e9, -31.5], "s11_ends_db": [-14.5, -10.3],
        "axial_ratio_minima": [[2.46e9, 0.85], [2.82e9, 0.65]],
        "axial_ratio_hump": [2.65e9, 2.25], "axial_ratio_ends_db": [8.1, 6.75],
        "axial_ratio_below_3db_hz": [2.36e9, 2.92e9],
        "gain_db": {"2.2": 8.3, "2.5": 8.7, "2.6": 8.65, "2.8": 8.2, "3.0": 7.75},
    },
    "via_fence_line": {
        # taken off the pixels of the three plots of the page: the notches of S21 as
        # [Hz, dB], and its level in dB at frequencies in GHz. A curve of the page has a point
        # every 0.33 GHz (0.13 GHz for the measured board) and a pixel is 0.14 GHz (0.06 GHz)
        # and 0.07 to 0.14 dB, so a notch is where it is drawn to 0.2 GHz (0.1 GHz) and may be
        # deeper than it is drawn
        "open": {"notches": [[45.75e9, -4.6], [55.05e9, -10.7], [62.65e9, -21.5],
                             [70.6e9, -23.4], [80.15e9, -19.8], [91.95e9, -23.4]]},
        "fence": {"s21_db": {"50": -0.22, "60": -0.28, "70": -0.39, "80": -0.39, "90": -0.84,
                             "99": -1.01}},
        "measured": {
            "notches": [[35.55e9, -10.1], [38.64e9, -14.0]],
            "s21_db": {"10": -0.13, "20": -0.17, "33": -0.77, "37": -4.4},
            # the two curves of Sain and Melde that the page draws with its own, from the files
            # its notebook reads them from (PAPER_CURVES): their finite-element solver, with a
            # point every 0.08 to 0.17 GHz around its notches, and their measurement, where
            # the first notch is a shoulder of -3.8 dB from 36.5 to 37.2 GHz. The lowest
            # points of the files, and their levels between two points
            "paper": {"finite elements": {"notches": [[35.69e9, -9.07], [38.78e9, -12.48]],
                                          "s21_db": {"10": -0.04, "20": -0.10, "33": -0.77,
                                                     "37": -4.71}},
                      "measured": {"notches": [[38.67e9, -5.57]],
                                   "s21_db": {"10": -0.13, "20": -0.49, "33": -0.95,
                                              "37": -3.82}}},
        },
    },
}

#: Where the notebook of the coplanar line keeps the two curves of Sain and Melde for the board
#: that was measured, as frequency in GHz and S21 in dB: their measurement and their
#: finite-element solver. The files are not copied into this repository;
#: ``python -m validation.published paper`` compares the stored runs with them when it is given
#: them.
PAPER_CURVES = tuple("https://github.com/flexcompute/tidy3d-notebooks/blob/pre/2.10/misc/" + name
                     for name in ("gcpw_sain_experimental.csv", "gcpw_sain_simulated.csv"))

#: The frequencies, in GHz, at which the circularly polarized patch has its far field taken:
#: every 25 MHz of its band.
CIRCULAR_FAR = tuple(round(2.2 + 0.025 * k, 3) for k in range(33))

#: The three boards of the via-fence example, in um: the width of a side ground; for the vias,
#: their distance from the centre line, their pitch and the distance of the first and the last
#: from the ends of the line; the band in GHz and the number of its points.
FENCE_BOARDS = {
    "open": {"side": 1600.0, "band": (1, 100, 397)},
    "fence": {"side": 1600.0, "vias": (400.0, 287.3, 127.0), "band": (1, 100, 397)},
    "measured": {"side": 1200.0, "vias": (1212.7, 508.0, 460.0), "band": (1, 40, 391)},
}


def edge_fed_patch(cells_per_wavelength: int = 20, refine: float = 1.0, far=(35.3,),
                   conductor: str = "copper") -> dict:
    """The antenna of the "Edge feed patch antenna benchmark": a patch with a slot, 2.6 mm
    wide, on a board of 6 x 10 x 0.254 mm with a permittivity of 2.2, over a ground plane as
    large as the board. A line 0.62 mm wide runs 1 mm in from the edge of the board and a line
    0.1 mm wide carries on for 1.5 mm to the patch; the 56 ohm port is across the wide line at
    the edge.

    The conductors of the page are 20 um of copper. Here they are sheets of that copper: its
    loss is counted, with the thickness, and its height is not drawn. With ``conductor`` set
    to ``"pec"`` they are perfect conductors, which is the model that another solver can take
    on the same grid.

    The small parts of this antenna set the cells: the board under the 0.1 mm line; the edge
    of the tab and the edge of the slot, 0.1 mm apart along x; the line and the ends of the
    arms, 0.29 mm apart along y. The numbers of cells are a tenth more than the builder asks for
    when the description leaves them out, which is what puts every one of these edges where it
    is drawn. ``refine`` multiplies all of them, for a look at the convergence, and ``far``
    lists the frequencies, in GHz, of the far field.
    """
    h = 0.254

    def n(cells: int) -> int:
        return math.ceil(cells * refine)

    sheets = {                                  # x from, to, y from, to
        "feed": (2.0, 3.0, -0.31, 0.31),
        "thin": (0.5, 2.0, -0.05, 0.05),
        "right": (-0.19, 0.5, -0.62, 0.6),
        "bar": (-2.1, 0.5, -1.1, -0.62),
        "left": (-2.1, -1.4, -0.62, 0.6),
        "tab": (-1.3, -0.3, -2.1, -1.1),
    }
    return {
        "title": ("Edge-fed patch antenna at 35.3 GHz "
                  "(Tidy3D example EdgeFeedPatchAntennaBenchmark)"),
        "unit": "mm",
        "frequency": {"min": 25, "max": 40, "unit": "GHz", "points": 601},
        "materials": {"board": {"permittivity": 2.2, "loss_tangent": 0.0009},
                      **({"copper": {"conductivity": 5.8e7, "thickness": 0.02}}
                         if conductor == "copper" else {})},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, -h / 2], "size": [6, 10, h],
             "material": "board"},
            {"name": "ground", "shape": "box", "center": [0, 0, -h], "size": [6, 10, 0],
             "material": conductor},
        ] + [{"name": name, "shape": "box", "center": [(x0 + x1) / 2, (y0 + y1) / 2, 0],
              "size": [x1 - x0, y1 - y0, 0], "material": conductor}
             for name, (x0, x1, y0, y1) in sheets.items()],
        "ports": [{"name": "feed", "center": [3, 0, -h / 2], "size": [0, 0.62, h],
                   "voltage_axis": "z", "impedance": 56}],
        "monitors": [{"name": "pattern", "type": "far_field", "frequencies": list(far)}],
        # half a wavelength of air at 35.3 GHz around the board, as on the page
        "domain": {"padding": 0.5 * 299.792458 / 35.3},
        "mesh": {"cells_per_wavelength": cells_per_wavelength, "gap_cells": n(26),
                 "min_cells": {"board": [0, 0, n(18)], "thin": [0, n(5), 0],
                               "feed": [0, n(5), 0], "bar": [0, n(4), 0],
                               "left": [n(15), n(8), 0], "right": [n(14), 0, 0],
                               "tab": [n(21), 0, 0]}},
    }


def filter_strips(design: str = "published") -> tuple[list, float, float]:
    """The strips of the coupled-line filter, laid out as on the page: section after section
    along x, from the upper left to the lower right, centred at the origin. Returns the two
    strips of every section as ``(x from, x to, y from, y to)`` and the extent of the filter
    along x and along y, in mm."""
    # to the nanometre, in a binary fraction: the ends of two strips that meet are then one
    # number, whichever of the two boxes it is taken from
    widths, lengths, gaps = ([round(v * 2 ** 20) / 2 ** 20 for v in FILTER_SECTIONS[design][key]]
                             for key in ("widths", "lengths", "gaps"))
    total_w, before = 0.0, 0.0
    for w, g in zip(widths, gaps):
        total_w += w + g + max(w - before, 0.0)
        before = w
    strips, x, top, before_w, before_g = [], -sum(lengths) / 2, total_w / 2, 0.0, 0.0
    for length, w, g in zip(lengths, widths, gaps):
        top += -before_w - before_g + min(w - before_w, 0.0)
        strips += [(x, x + length, top - w, top), (x, x + length, top - 2 * w - g, top - w - g)]
        x, before_w, before_g = x + length, w, g
    return strips, sum(lengths), total_w


def coupled_line_filter(design: str = "published", cells_per_wavelength: int = 40,
                        cells_h: int = 26, cells_w: int = 8, gap_cells: int = 4,
                        points: int = 401) -> dict:
    """The bandpass filter of "Designing and optimizing a coupled line bandpass filter": four
    sections of two coupled strips each on 1.56 mm of permittivity 4.3 over a ground plane,
    which make an input line, three half-wave resonators and an output line. ``design`` is
    ``"published"`` or ``"optimized"`` (:data:`FILTER_SECTIONS`). The two 50 ohm ports are at
    the open ends of the first and the last strip, between strip and ground.

    The strips of the page are 35 um thick. Here they are sheets.

    ``cells_w`` is the least number of cells across a strip, ``gap_cells`` the number across
    the gap between the two strips of a section and ``cells_h`` that through the board. The
    cells of a gap can be no smaller than the cells above and below the strips allow, which is
    why the board has so many: 26 are what four cells across the narrowest gap, 0.134 mm, take.
    """
    h = 1.56
    strips, total_l, total_w = filter_strips(design)
    wave = 299.792458 / 6.0                       # mm, at the centre of the band
    names = [f"strip {n // 2 + 1}{'ab'[n % 2]}" for n in range(len(strips))]
    first, last = strips[0], strips[-1]
    return {
        "title": f"Coupled-line bandpass filter, {design} (Tidy3D example "
                 "CoupledLineBandpassFilter)",
        "unit": "mm",
        "frequency": {"min": 2, "max": 10, "unit": "GHz", "points": points},
        "materials": {"board": {"permittivity": 4.3}},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, -h / 2], "size": [BIG, BIG, h],
             "material": "board"},
        ] + [{"name": name, "shape": "box", "center": [(x0 + x1) / 2, (y0 + y1) / 2, 0],
              "size": [x1 - x0, y1 - y0, 0], "material": "pec"}
             for name, (x0, x1, y0, y1) in zip(names, strips)],
        "ports": [{"name": n, "center": [x, (y0 + y1) / 2, -h / 2], "size": [0, y1 - y0, h],
                   "voltage_axis": "z", "impedance": 50}
                  for n, x, (_, _, y0, y1) in (("1", first[0], first), ("2", last[1], last))],
        "drive": "1",
        # the box of the page: a fifth of a wavelength wider than the filter along x and y,
        # an eighth of a wavelength of air above the board; its floor is the ground plane
        "domain": {"center": [0, 0, wave / 16 - h / 2],
                   "size": [total_l + wave / 5, total_w + wave / 5, h + wave / 8]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": {"cells_per_wavelength": cells_per_wavelength, "gap_cells": gap_cells,
                 "min_cells": {"board": [0, 0, cells_h],
                               **{name: [0, cells_w, 0] for name in names}}},
    }


def hybrid_filter(cells_per_wavelength: int = 20, refine: float = 1.0,
                  conductor: str = "copper", points: int = 481) -> dict:
    """The filter of "Hybrid microstrip/co-planar waveguide bandpass filter" on a board of
    30 x 20 x 0.635 mm with a permittivity of 10.8. The ground plane, under the board, has an
    opening of 17.54 x 3.12 mm with a strip of 16.9 x 0.92 mm in it, the resonator, and two
    strips of 9.18 x 0.92 mm that grow from its long sides towards the resonator and leave
    0.18 mm. On top, a 0.6 mm line comes in from either end of the board and widens to 0.92 mm
    over the last 3.7 mm, which lie above the ends of the resonator. The two 50 ohm ports are
    at the ends of the board, between line and ground plane.

    The conductors of the page are 35 um of copper. Here they are sheets of that copper, with
    a surface impedance that holds over the whole band, or perfect conductors with
    ``conductor`` set to ``"pec"``.

    The ends of the pads and of the two strips are 0.16 mm apart along x, and so are the edges
    of the lines and the pads along y, in two planes: the cells there are the 0.08 mm that put
    each of these edges where it is drawn. The gaps of the ground plane, which are between
    0.18 and 9.5 mm wide, are left to the grid: one number of cells for all of them
    (``mesh.gap_cells``) fits none. ``refine`` multiplies the numbers of cells.
    """
    h = 0.635

    def n(cells: int) -> int:
        return math.ceil(cells * refine)

    top = {                                     # x from, to, y from, to
        "feed 1": (-15.0, -8.45, -0.3, 0.3), "pad 1": (-8.45, -4.75, -0.46, 0.46),
        "pad 2": (4.75, 8.45, -0.46, 0.46), "feed 2": (8.45, 15.0, -0.3, 0.3),
    }
    bottom = {
        "ground left": (-15.0, -8.77, -10.0, 10.0), "ground right": (8.77, 15.0, -10.0, 10.0),
        "ground upper": (-8.77, 8.77, 1.56, 10.0), "ground lower": (-8.77, 8.77, -10.0, -1.56),
        "stub upper": (-4.59, 4.59, 0.64, 1.56), "stub lower": (-4.59, 4.59, -1.56, -0.64),
        "resonator": (-8.45, 8.45, -0.46, 0.46),
    }
    return {
        "title": "Ultra-wideband filter of microstrip and coplanar line (Tidy3D example "
                 "HybridMicrostripCPWBandpassFilter)",
        "unit": "mm",
        "frequency": {"min": 1, "max": 13, "unit": "GHz", "points": points},
        **({"loss": "wideband"} if conductor == "copper" else {}),
        "materials": {"board": {"permittivity": 10.8},
                      **({"copper": {"conductivity": 6e7, "thickness": 0.035}}
                         if conductor == "copper" else {})},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, 0], "size": [30, 20, h],
             "material": "board"},
        ] + [{"name": name, "shape": "box", "center": [(x0 + x1) / 2, (y0 + y1) / 2, z],
              "size": [x1 - x0, y1 - y0, 0], "material": conductor}
             for z, sheets in ((h / 2, top), (-h / 2, bottom))
             for name, (x0, x1, y0, y1) in sheets.items()],
        "ports": [{"name": n, "center": [x, 0, 0], "size": [0, 0.6, h], "voltage_axis": "z",
                   "impedance": 50} for n, x in (("1", -15.0), ("2", 15.0))],
        "drive": "1",
        # the box of the page
        "domain": {"center": [0, 0, 0], "size": [50, 40, 20]},
        "mesh": {"cells_per_wavelength": cells_per_wavelength,
                 "min_cells": {"board": [0, 0, n(10)],
                               **{f"pad {k}": [n(48), n(10), 0] for k in (1, 2)},
                               **{f"feed {k}": [0, n(5), 0] for k in (1, 2)},
                               **{f"stub {k}": [n(117), n(6), 0] for k in ("upper", "lower")}}},
    }


def circular_patch(cells_per_wavelength: int = 20, refine: float = 1.0, far=CIRCULAR_FAR,
                   gap: float = 1.0) -> dict:
    """The antenna of "Circularly polarized patch antenna with parasitic strips": a board of
    73 x 73 x 1 mm with a permittivity of 2.55, held 14 mm above a ground plane of 130 x 130 mm.
    On top of the board lie a patch of 39 x 39 mm with two opposite corners cut off, 21 mm
    along either side, and four strips of 15 x 36 mm around it, 2 mm from the patch. Two pins
    of 0.65 mm radius stand on the ground plane and end in pads under the board: one below
    the centre of the patch, and the feed 15 mm from it along x. All conductors are perfect,
    as on the page.

    Three things are drawn in another way than on the page, which has 20 um of metal and a
    coaxial opening in the ground plane:

    - The patch is as thick as one cell of the board (a quarter of a millimetre with
      ``refine`` at 1): a polygon needs a thickness. ``refine`` makes the cells smaller and
      the patch thinner with them. The four strips are sheets, in the plane of its underside.
    - A pin is a strip 2.6 mm wide, which acts like a wire of a quarter of that radius, and
      its pad is a rectangle as wide as the strip with the area of the round pad of the page
      (1.7 mm radius at the feed, 2 mm at the centre).
    - The 50 ohm port is a gap of ``gap`` mm between the ground plane and the foot of the feed
      pin.

    The cells are half a millimetre over the board, a quarter of the 2 mm between the patch
    and the strips, divided by ``refine``; across the pads they are a little smaller, which
    lets the edges of the two pads, 0.67 mm apart along y, act where they are drawn. ``far``
    lists the frequencies, in GHz, of the far field; a monitor takes eight of them, so there
    are as many monitors as that needs.
    """
    board, height, half = 73.0, 14.0, 19.5

    def n(cells: int) -> int:
        return math.ceil(cells * refine)

    metal = 1.0 / n(4)                          # one cell of the board
    wide = 2.6                                  # a strip that acts like a wire of 0.65 mm radius
    cut = half - 21.0
    strips = {                                  # x from, to, y from, to
        "left": (-36.5, -21.5, -28.5, 7.5), "right": (21.5, 36.5, -7.5, 28.5),
        "lower": (-7.5, 28.5, -36.5, -21.5), "upper": (-28.5, 7.5, 21.5, 36.5),
    }
    pads = {"feed": (15.0, 1.7), "short": (0.0, 2.0)}       # x of the pin, radius of its pad
    far = list(far)
    return {
        "title": "Circularly polarized patch with parasitic strips (Tidy3D example "
                 "CircularlyPolarizedPatchAntenna)",
        "unit": "mm",
        "frequency": {"min": 2.2, "max": 3.0, "unit": "GHz", "points": 161},
        "materials": {"board": {"permittivity": 2.55, "loss_tangent": 0.002}},
        "objects": [
            {"name": "ground", "shape": "box", "center": [0, 0, -height], "size": [130, 130, 0],
             "material": "pec"},
            {"name": "board", "shape": "box", "center": [0, 0, 0.5], "size": [board, board, 1],
             "material": "board"},
            {"name": "patch", "shape": "polygon", "axis": "z", "range": [1, 1 + metal],
             "vertices": [[-half, -half], [cut, -half], [half, -cut], [half, half],
                          [-cut, half], [-half, cut]], "material": "pec"},
        ] + [{"name": name, "shape": "box", "center": [(x0 + x1) / 2, (y0 + y1) / 2, 1],
              "size": [x1 - x0, y1 - y0, 0], "material": "pec"}
             for name, (x0, x1, y0, y1) in strips.items()
        ] + [{"name": f"{name} pad", "shape": "box", "center": [x, 0, 0],
              "size": [wide, math.pi * radius ** 2 / wide, 0], "material": "pec"}
             for name, (x, radius) in pads.items()
        ] + [
            {"name": "feed pin", "shape": "box", "center": [15, 0, (gap - height) / 2],
             "size": [wide, 0, height - gap], "material": "pec"},
            {"name": "short pin", "shape": "box", "center": [0, 0, -height / 2],
             "size": [wide, 0, height], "material": "pec"},
        ],
        "ports": [{"name": "feed", "center": [15, 0, gap / 2 - height], "size": [wide, 0, gap],
                   "voltage_axis": "z", "impedance": 50}],
        "monitors": [{"name": f"pattern {k // 8 + 1}", "type": "far_field",
                      "frequencies": far[k:k + 8]} for k in range(0, len(far), 8)],
        # half a wavelength of air at 2.2 GHz around the ground plane, as on the page
        "domain": {"padding": 0.5 * 299.792458 / 2.2},
        "mesh": {"cells_per_wavelength": cells_per_wavelength,
                 "min_cells": {"board": [n(146), n(146), n(4)], "short pad": [0, n(11), 0],
                               "feed pin": [0, 0, n(14)], "short pin": [0, 0, n(14)]}},
    }


def via_fence_line(model: str = "fence", cells_per_wavelength: int = 20, refine: float = 1.0,
                   conductor: str = "copper", thick: bool = False,
                   posts: str = "square", margin: float = 0.0) -> dict:
    """The line of "Grounded co-planar waveguide with via fence", in micrometres: a strip
    177.8 wide and 6000 long with a side ground 101.6 away on either hand, on a board 101.6
    thick with a permittivity of 3.5 and a loss tangent of 0.002, over a ground plane. Board
    and ground plane go on beyond the ends of the line and the edges of the side grounds.
    ``model`` is one of :data:`FENCE_BOARDS`: "open", side grounds 1600 wide and no vias;
    "fence", with a via of 76.2 radius every 287.3 along the line, 400 from its centre line;
    "measured", the board of the paper, with side grounds 1200 wide and a via every 508, at
    1212.7. The vias join the side grounds to the ground plane. A round conductor is drawn in
    the steps of the grid and settles slowly as the cells shrink (validation/README.md, "A
    round via"), so each via is the square post that acts as the round one, with a side of
    its radius over 0.59; ``posts`` set to ``"round"`` draws it round.

    The line is the same on both hands, so one half of it is enough: the plane through the
    middle of the strip is a magnetic wall, as on the page. At either end a port of 100 ohm
    bridges the gap between the strip and the side ground over the last 50.8 of the line,
    which with the other half makes the 50 ohm of the line. The page has 50: the first round
    via of its fence ends 0.8 further on, and a cell of 0.8 between the two would cost the
    run some ten times its time steps.

    The conductors of the page are 17.78 um of copper. Here the strip, the side grounds and
    the ground plane are sheets of that copper, with a surface impedance that holds over the
    whole band, as the loss tangent of the board does; the vias are perfect conductors. With
    ``conductor`` set to ``"pec"`` every conductor is perfect and the board has no loss,
    which is the model that another solver can take on the same grid.

    With ``thick`` the strip and the side grounds are blocks 17.78 thick on top of the board
    instead, as on the page: a sheet leaves out the field on the side walls of the metal,
    which is a sixth as thick as the board. A box of air named "gap" between the two blocks
    carries the cells of the gap, which ``gap_cells`` gives to a gap between sheets only. The
    ground plane stays a sheet. The edges of a block lie on grid lines without the correction
    that the mesh gives to the edges of a sheet, so a block settles slowly as the cells
    shrink, which is why the builder asks for sheets.

    The box is that of the page, whose absorbing layers begin 0.88 mm above the board, 0.75
    mm beyond the ends of the line and 1 to 1.4 mm beside the side grounds; ``margin`` moves
    each of them that much further out.

    The cells are a sixth of the board, of the gap and of a via across, and 25 along the
    line, two to a port; ``refine`` divides them. A gap that a port bridges from edge to edge
    is the gap of that port to the mesh generator and takes three cells, which is meant for
    the feed gap of a dipole and not for 6 mm of line. The ports here therefore reach 0.01
    over the edge of each sheet: they take the same cells, and the gap keeps ``gap_cells``.
    """
    board = FENCE_BOARDS[model]
    h, half, inner, length, radius = 101.6, 88.9, 190.5, 6000.0, 76.2
    far = 1e5                                   # larger than the domain, for what fills it
    lap = 0.01                                  # of a port over the two sheets it joins
    reach = 50.8                                # of a port along the line
    lossy = conductor == "copper"
    foil = 17.78
    t = foil if thick else 0.0                  # of the strip and the side grounds as drawn
    # a sheet is told how thick its foil is; a block is drawn with it
    materials = {"board": {"permittivity": 3.5, **({"loss_tangent": 0.002} if lossy else {})}}
    if lossy:
        materials["copper"] = {"conductivity": 5.8e7, "thickness": foil}
    if lossy and thick:
        materials["copper block"] = {"conductivity": 5.8e7}
    line = "copper block" if lossy and thick else conductor

    def n(cells: int) -> int:
        return math.ceil(cells * refine)

    vias = []
    if "vias" in board:
        offset, pitch, first = board["vias"]
        count = int((length - 2 * first + 10.0) // pitch) + 1
        side = round(radius / 0.59, 3)          # of the square post that acts as the round one
        shape = ({"shape": "cylinder", "axis": "z", "radius": radius, "length": h}
                 if posts == "round" else {"shape": "box", "size": [side, side, h]})
        vias = [{"name": f"via {k + 1}", **shape,
                 "center": [offset, round(first - length / 2 + k * pitch, 6), -h / 2],
                 "material": "pec"} for k in range(count)]
    low, high, points = board["band"]
    return {
        "title": f"Coplanar line over a ground plane, {model} (Tidy3D example "
                 "GroundedCPWViaFence)",
        "unit": "um",
        "frequency": {"min": low, "max": high, "unit": "GHz", "points": points},
        **({"loss": "wideband"} if lossy else {}),
        "materials": materials,
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, -h / 2], "size": [far, far, h],
             "material": "board"},
            {"name": "ground", "shape": "box", "center": [0, 0, -h], "size": [far, far, 0],
             "material": conductor},
            # the whole strip: the wall at x = 0 keeps the half of it that is simulated
            {"name": "strip", "shape": "box", "center": [0, 0, t / 2],
             "size": [2 * half, length, t], "material": line},
            {"name": "side", "shape": "box", "center": [inner + board["side"] / 2, 0, t / 2],
             "size": [board["side"], length, t], "material": line},
        ] + ([{"name": "gap", "shape": "box", "center": [(half + inner) / 2, 0, t / 2],
               "size": [inner - half, length, t], "material": "air"}] if t else []) + vias,
        "ports": [{"name": name, "center": [(half + inner) / 2, y, 0],
                   "size": [inner - half + 2 * lap, reach, 0], "voltage_axis": "x",
                   "impedance": 100}
                  for name, y in (("1", (reach - length) / 2), ("2", (length - reach) / 2))],
        "drive": "1",
        # the box of the page, from its magnetic wall to one side, and ``margin`` more of it
        # towards each absorbing layer
        "domain": {"center": [(2800 + margin) / 2, 0, (880.62 + margin - h) / 2],
                   "size": [2800 + margin, 7500 + 2 * margin, 880.62 + margin + h]},
        "boundaries": {"x": ["pmc", "pml"], "y": "pml", "z": ["pec", "pml"]},
        "mesh": {"cells_per_wavelength": cells_per_wavelength, "gap_cells": n(6),
                 "min_cells": {"board": [0, 0, n(6)], "strip": [n(5), n(240), n(1) if t else 0],
                               **({"gap": [n(6), 0, 0]} if t else {}),
                               **{via["name"]: [n(6), n(6), 0] for via in vias}}},
    }
