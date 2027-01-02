# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Geometry files in COMSOL's own format, binary and as text. The files are made here from the description of
the format, in its present versions and in those before COMSOL 6; reading and measuring them takes no Gmsh."""

import math
import struct

import numpy as np
import pytest

from openem.migrate import boundaries, geometry_file
from openem.migrate.solids import SolidsError

HALF = math.sqrt(0.5)


class Binary:
    def __init__(self):
        self.out = b""

    def number(self, *values):
        self.out += struct.pack(f"<{len(values)}i", *values)

    def flag(self, value):
        self.out += bytes([value])

    def text(self, word):
        self.number(len(word), *map(ord, word))

    def reals(self, *values):
        self.out += struct.pack(f"<{len(values)}d", *values)


class Text:
    def __init__(self):
        self.out = b"# Created by COMSOL Multiphysics.\n"

    def number(self, *values):
        self.out += " ".join(map(str, values)).encode() + b" \n"

    def flag(self, value):
        self.out += b"%d # yes or no\n" % value

    def text(self, word):
        self.out += f"{len(word)} {word} # a word\n\n".encode()

    def reals(self, *values):
        self.out += " ".join(f"{v:.17g}" for v in values).encode() + b"\n"


class Records:
    """Curves and surfaces as they stand in a file: as of COMSOL 6, or ``old``."""

    def __init__(self, to, old: bool):
        self.to, self.old = to, old

    def _begin(self, kind, now, across, known=True, before=0):
        """``now`` and ``before``: the versions of the class, as of COMSOL 6 and in an old file."""
        self.to.text(kind)
        self.to.number(before if self.old else now)
        if self.old:
            self.to.number(0, across, 0, 0)
            self.to.flag(1)                                  # no transformation
        elif known:
            self.to.number(across)

    def line(self, a, b):
        """Straight, from ``a`` at 0 to ``b`` at 1."""
        a, b = np.array(a, float), np.array(b, float)
        long = np.linalg.norm(b - a)
        self._begin("Straight", 1, len(a))
        self.to.reals(*a, *(b - a) / long, long)

    def chain(self, *points):
        self._begin("PolChain", 1, 2, known=False)
        if self.old:
            self.to.number(2)
        self.to.number(len(points))
        self.to.reals(*np.ravel(points))

    def _points(self, rows):
        rows = np.array(rows, float)
        if self.old:                                         # the weight beside the point itself
            rows = np.concatenate((rows[..., :-1] / rows[..., -1:], rows[..., -1:]), axis=-1)
        self.to.reals(*rows.ravel())

    def bezier(self, rows):
        """A curve with these control points in homogeneous coordinates."""
        across, degree = len(rows[0]) - 1, len(rows) - 1
        self._begin("BezierCurve", 1, across)
        if self.old:
            self.to.number(degree, 1, len(rows))
        else:
            self.to.flag(1)
            self.to.number(degree)
        self._points(rows)

    def spline(self, rows):
        """The same as a spline."""
        across, degree = len(rows[0]) - 1, len(rows) - 1
        self._begin("BSplineCurve", 2, across)
        knots = [0.0] * (degree + 1) + [1.0] * (degree + 1)
        if self.old:
            self.to.number(1, degree)
            self.to.flag(1)
            self.to.number(1, len(knots))
            self.to.reals(*knots)
            self.to.number(len(rows), 1, across)
        else:
            self.to.flag(1)
            self.to.flag(0)
            self.to.number(degree, len(knots))
            self.to.reals(*knots)
        self._points(rows)

    def triangle(self, a, b, c):
        """The plane through three points."""
        self._begin("BezierTri", 1, 3, known=False)
        if self.old:
            self.to.number(0, 1, 3)
            self.to.reals(*(v for p in (a, b, c) for v in (*p, 1.0)))
        else:
            self.to.reals(*a, *b, *c)

    def bent(self, rows):
        """A spline surface of the second degree in the first parameter, and straight in the second. In an old
        file it has version 1, which also says of both parameters that it is not periodic in them."""
        rows = np.array(rows, float).reshape(2, 3, 4)
        self._begin("BSplineSurf", 2, 3, known=False, before=1)
        knots = (0.0, 0, 0, 1, 1, 1), (0.0, 0, 1, 1)
        if self.old:
            self.to.number(2, 2, 1)
            self.to.flag(1)
            self.to.number(2, 0, 0, 2)
        else:
            self.to.flag(1)
            self.to.number(2, 1)
            self.to.flag(0)
            self.to.flag(0)
        for u in knots:
            self.to.number(len(u))
            self.to.reals(*u)
        if self.old:
            self.to.number(3, 2, 3)
            rows = rows.transpose(1, 0, 2)
        self._points(rows)

    def circle(self, center, radius):
        self._begin("Ellipse", 1, 2)
        self.to.reals(*center)
        self.to.flag(0)
        self.to.reals(radius, 0.0, 1.0, 0.0)
        if self.old:
            self.to.flag(0)


def beginning(to, kind, version, count=1):
    """The head of a file with ``count`` objects, and of the first of them."""
    to.number(0, 1)
    to.number(count)
    for k in range(count):
        to.text(f"b{k + 1}")
    to.number(count)
    for _ in range(count):
        to.text("obj")
    begun(to, kind, version)


def begun(to, kind, version, dimension=None):
    to.number(0, 0, 1)
    to.text(kind)
    to.number(version)
    to.number(dimension if dimension is not None else int(kind[-1:]) if kind[-1:].isdigit() else 0)
    if version > 1:
        to.flag(1)
    to.reals(1e-10, 1e-10)


def quarter(k, z=None):
    """A quarter of the circle of radius 1 in homogeneous coordinates, the first one from x to y."""
    c, s = (round(f(k * math.pi / 2)) for f in (math.cos, math.sin))
    rows = []
    for (x, y), w in zip(((1, 0), (1, 1), (0, 1)), (1.0, HALF, 1.0)):
        at = (c * x - s * y, s * x + c * y, *(() if z is None else (z,)))
        rows.append([v * w for v in at] + [w])
    return rows


def rod(to, old=False, heights=(0.0, 1.0, 3.0), version=None, kind="Geom3"):
    """A rod of radius 1 along z that is cut across, so that it has two domains with a face between them, each
    with a wall of four parts. Its corners, edges and faces stand here in an order of their own."""
    draw, levels = Records(to, old), len(heights)
    beginning(to, kind, version if version is not None else 1 if old else 3)
    corners = [(*quarter(k)[0][:2], z) for z in heights for k in range(4)]
    to.number(len(corners))
    for p in corners:
        to.reals(*p)
        to.number(-1)
        to.reals(math.nan)
    arcs = [(4 * n + k, 4 * n + (k + 1) % 4) for n in range(levels) for k in range(4)]
    posts = [(4 * n + k, 4 * n + 4 + k) for n in range(levels - 1) for k in range(4)]
    faces, uses = [], []                   # (up, down, surface) and (edge, left, right, surface, curve in it)
    for n in range(levels):                                  # the discs look up
        for k in range(4):
            uses.append((4 * n + k, n, None, n, ("arc", k)))
        faces.append((n + 1 if n < levels - 1 else 0, n, n))
    for n in range(levels - 1):                              # the walls look out
        for k in range(4):
            here = len(faces)
            uses += [(4 * n + k, here, None, here, ("chain", (0, 0), (1, 0))),
                     (len(arcs) + 4 * n + (k + 1) % 4, here, None, here, ("chain", (1, 0), (1, 1))),
                     (4 * n + 4 + k, None, here, here, ("chain", (0, 1), (1, 1))),
                     (len(arcs) + 4 * n + k, None, here, here, ("chain", (0, 0), (0, 1)))]
            faces.append((0, n + 1, here))
    edges = arcs + posts
    places = list(dict.fromkeys((corner, surface) for edge, _, _, surface, _ in uses
                                for corner in edges[edge]))
    to.number(len(places))                                   # the corners in the surfaces
    for corner, surface in places:
        to.number(corner + 1)
        to.reals(0.0, 0.0)
        to.number(-1, surface + 1)
        to.reals(math.nan)
    to.number(len(edges))
    for n, (a, b) in enumerate(edges):
        to.number(a + 1, b + 1)
        to.reals(0.0, 1.0)
        to.number(-1, n + 1)
        to.reals(math.nan)
    shared = len(edges) if old else 0                        # old files have curves and surfaces in one list
    to.number(len(uses))
    for n, (edge, left, right, surface, _) in enumerate(uses):
        to.number(edge + 1, *(places.index((corner, surface)) + 1 for corner in edges[edge]))
        to.reals(0.0, 1.0)
        to.number(*(0 if side is None else side + 1 for side in (left, right)), n + 1, surface + 1 + shared)
        to.reals(math.nan)
    to.number(len(faces))
    for up, down, surface in faces:
        to.number(up, down, surface + 1 + shared)
        to.reals(math.nan)
    to.number(len(edges) + (len(faces) if old else 0))
    for a, _ in arcs:
        draw.bezier(quarter(a % 4, heights[a // 4]))
    for a, b in posts:
        draw.line(corners[a], corners[b])
    if not old:
        to.number(len(faces))
    for z in heights:
        draw.triangle((-1, -1, z), (1, -1, z), (-1, 1, z))
    for n in range(levels - 1):
        for k in range(4):
            draw.bent([quarter(k, heights[n]), quarter(k, heights[n + 1])])
    to.number(len(uses))
    for *_, (what, *given) in uses:
        if what == "arc":                                    # in the plane of the disc, from 0 to 1 across it
            rows = [[(x + w) / 2, (y + w) / 2, w] for x, y, w in quarter(*given)]
            draw.spline(rows)
        else:
            draw.chain(*given)
    to.number(0)                                             # no attributes


def frame(to, old=False):
    """A plane square with the side 4 around a disc of radius 1, which is the second domain."""
    draw = Records(to, old)
    beginning(to, "Geom2", 1 if old else 2)
    square = [(-2, -2), (2, -2), (2, 2), (-2, 2)]
    corners = square + [quarter(k)[0][:2] for k in range(4)]
    to.number(8)
    for p in corners:
        to.reals(*p)
        to.number(-1)
        to.reals(math.nan)
    to.number(8)
    for k in range(4):
        to.number(k + 1, (k + 1) % 4 + 1)
        to.reals(0.0, 1.0)
        to.number(1, 0, k + 1)
        to.reals(math.nan)
    for k in range(4):
        to.number(k + 5, (k + 1) % 4 + 5)
        to.reals(k * math.pi / 2, (k + 1) * math.pi / 2)
        to.number(2, 1, 5)
        to.reals(math.nan)
    to.number(5)
    for a, b in zip(square, square[1:] + square[:1]):
        draw.line(a, b)
    draw.circle((0.0, 0.0), 1.0)
    to.number(0)


def written(path, draw, **how):
    to = Binary() if path.suffix == ".mphbin" else Text()
    draw(to, **how)
    path.write_bytes(to.out)
    return path


# -- reading --------------------------------------------------------------------------------------

@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("end", ["mphbin", "mphtxt"])
def test_the_measures_of_a_rod(tmp_path, end, old):
    """Discs with the area pi, walls of a quarter of 2 pi times their height, and the volumes with them."""
    path = written(tmp_path / f"rod.{end}", rod, old=old)
    assert geometry_file.holds_one(path)
    g, = geometry_file.read(path)
    assert (g.dimension, g.domains, len(g.corners), len(g.edges["ends"]), len(g.faces["surface"])) \
        == (3, 2, 12, 20, 11)
    areas, flux = boundaries.measures(g)
    assert areas == pytest.approx([math.pi] * 3 + [math.pi / 2] * 4 + [math.pi] * 4, rel=1e-7)
    assert boundaries.volumes(g, flux) == pytest.approx([math.pi, 2 * math.pi], rel=1e-7)
    assert flux[:3, :3] == pytest.approx(np.tile([0, 0, math.pi], (3, 1)), abs=1e-7)


@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("end", ["mphbin", "mphtxt"])
def test_the_areas_of_a_drawing(tmp_path, end, old):
    g, = geometry_file.read(written(tmp_path / f"frame.{end}", frame, old=old))
    assert (g.dimension, g.domains) == (2, 2)
    areas, _ = boundaries.measures(g)
    assert areas == pytest.approx([16 - math.pi, math.pi], rel=1e-7)


def test_a_broken_file_is_an_error_that_says_so(tmp_path):
    """Whatever stands in a file: it is an error of the importer, or a geometry. It never asks for more memory
    than the file has bytes for."""
    whole = written(tmp_path / "rod.mphbin", rod).read_bytes()
    path = tmp_path / "broken.mphbin"
    for length in range(0, len(whole) - 4, 97):
        path.write_bytes(whole[:length])
        with pytest.raises(SolidsError):
            geometry_file.read(path)
    rng, refused = np.random.default_rng(1), 0
    for _ in range(300):
        data = bytearray(whole)
        data[rng.integers(len(data))] = rng.integers(256)
        path.write_bytes(data)
        try:
            for g in geometry_file.read(path):
                boundaries.outlines(g)
        except SolidsError:
            refused += 1
    assert refused > 50
    for words in (b"", b"solid", b"PK\x03\x04" * 40):
        path.write_bytes(words)
        assert not geometry_file.holds_one(path)
        with pytest.raises(SolidsError):
            geometry_file.read(path)


def test_what_is_not_read_is_named(tmp_path):
    path = tmp_path / "rod.mphbin"
    with pytest.raises(SolidsError, match="version 9 of Geom3, and 3 is the last"):
        geometry_file.read(written(path, rod, version=9))
    with pytest.raises(SolidsError, match="rod.mphbin holds a mesh"):
        geometry_file.read(written(path, rod, kind="Mesh"))
    with pytest.raises(SolidsError, match="an object of the class Geom1"):
        geometry_file.read(written(path, rod, kind="Geom1"))


# -- as bodies, which takes Gmsh ------------------------------------------------------------------

@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("scale", [1.0, 25.4])
def test_a_rod_becomes_solids_with_the_numbers_of_the_file(tmp_path, old, scale):
    pytest.importorskip("gmsh")
    from openem.migrate.solids import Solids

    g, = geometry_file.read(written(tmp_path / "rod.mphbin", rod, old=old))
    with Solids(scale) as s:
        made = boundaries.bodies(s, g)
        assert not made.sheets and not made.loose and not made.notes
        shape = s.shape([d for body in made.domains for d in body])
        assert [len(v) for v in (shape.domains, shape.faces, shape.edges, shape.corners)] == [2, 11, 20, 12]
        place = {row["tag"]: row for row in shape.domains}
        rows = [place[d[1]] for d, in made.domains]
        assert [r["measure"] for r in rows] == pytest.approx([math.pi, 2 * math.pi], rel=1e-7)
        assert [r["center"][2] for r in rows] == pytest.approx([0.5, 2.0], rel=1e-7)
        face = {row["tag"]: row for row in shape.faces}
        assert [face[t]["center"][2] for _, t in made.faces] == pytest.approx(
            [0, 1, 3] + [0.5] * 4 + [2] * 4, abs=1e-7)


@pytest.mark.parametrize("end", ["mphbin", "mphtxt"])
def test_a_file_in_a_model(tmp_path, end):
    """Beside the project under its name, for one feature, and as the whole geometry: then the numbers are
    those of the file, in which the upper disc is face 3. By the rule of the importer that is not so."""
    pytest.importorskip("gmsh")
    import test_migrate_comsol as comsol

    written(tmp_path / f"rod.{end}", rod)
    there = (comsol.start("mm"),
             comsol.made(comsol.G, "imp1", "Import", filename=f"C:\\\\drawings\\\\rod.{end}"),
             comsol.material("one", "set(new int[]{1})", relpermittivity="2"),
             comsol.material("two", "set(new int[]{2})", relpermittivity="3"),
             comsol.condition("pec2", "PerfectElectricConductor", "set(new int[]{3})"), comsol.study())
    beside = comsol.read(tmp_path, *there, partial=True)
    whole = comsol.read(tmp_path, *there, partial=True, shapes={"geometry": tmp_path / f"rod.{end}"})
    told = [next(how for what, _, how in r.report.entries if "pec2" in what) for r in (beside, whole)]
    assert "middle (0, 0, 3)" in told[1] and "middle (0, 0, 3)" not in told[0]
    for out in (beside, whole):                            # the upper part fills what is around the lower one
        lower, = (o for o in out.description["objects"] if o["material"] == "one")
        assert (lower["shape"], lower["axis"], out.description["background"]) == ("cylinder", "z", "two")
        size = [*lower["center"], lower["radius"], lower["length"]]
        assert size == pytest.approx([0, 0, 0.5, 1, 1], abs=1e-6)
    named = comsol.read(tmp_path, *there, partial=True, shapes={"imp1": tmp_path / f"rod.{end}"})
    assert comsol.bare(named.description) == comsol.bare(beside.description)


@pytest.mark.parametrize("unit", ["um", "mm", "km"])
def test_a_file_is_as_exact_in_any_unit(tmp_path, unit):
    """The kernel works with lengths of some 100 whatever the numbers in the file are."""
    pytest.importorskip("gmsh")
    import test_migrate_comsol as comsol

    path = written(tmp_path / "rod.mphbin", rod, heights=(0.0, 3000.0, 9000.0))
    shape = comsol.built(comsol.start(unit), comsol.made(comsol.G, "imp1", "Import"),
                         shapes={"imp1": path}).shape
    assert sorted(row["measure"] for row in shape.domains) == pytest.approx(
        [3000 * math.pi, 6000 * math.pi], rel=1e-7)


def test_a_drawing_goes_into_a_plane_and_a_body_into_space(tmp_path):
    pytest.importorskip("gmsh")
    import test_migrate_comsol as comsol

    written(tmp_path / "frame.mphbin", frame)
    with pytest.raises(comsol.ComsolError, match="a geometry of 2 dimensions, and it goes into one of 3"):
        comsol.read(tmp_path, comsol.start("mm"),
                    comsol.made(comsol.G, "imp1", "Import", filename="frame.mphbin"), comsol.study())
