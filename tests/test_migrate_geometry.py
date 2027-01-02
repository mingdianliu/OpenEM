# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Geometry files in COMSOL's own format, binary and as text. The files are made here from the description of
the format, in its present versions and in those before COMSOL 6, and after the geometries in saved models;
reading and measuring them takes no Gmsh."""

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

    # -- the classes of curves that stand in saved models only ----------------------------------

    def on_surface(self, *points):
        """A chain in the parameters of a surface, as what COMSOL has worked out for a curve on it."""
        self.to.text("ParamCurve")
        self.to.number(2, 1, 1, 0, 0)
        self.chain(*points)
        self.to.reals(1e-5)

    def meeting(self, surfaces, first, second, rows):
        """The curve ``rows`` where two surfaces meet, and what it is in the parameters of either."""
        self.to.text("IsectCurve")
        self.to.number(2, *surfaces)
        for draw, given in ((self.spline, first), (self.chain, second), (self.bezier, rows)):
            draw(*given)
            self.to.reals(1e-5)
        self.to.number(0)
        self.to.flag(0)
        self.to.number(3)
        self.to.flag(1)

    def one_of_both(self, first, place):
        self.to.text("IsectParamCurve")
        self.to.number(1)
        self.to.flag(first)
        self.to.number(place)


#: the versions of a saved model
STORED = {"Geom2": 5, "Geom3": 8, "Geom3Virtual": 5, "VirtualTopo": 7}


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
    headed(to, kind, version, dimension)


def headed(to, kind, version, dimension=None):
    to.text(kind)
    to.number(version)
    to.number(dimension if dimension is not None else int(kind[-1:]) if kind[-1:].isdigit() else 0)
    if version > 1:
        to.flag(1)
    to.reals(1e-10, 1e-10)
    if version in STORED.values():
        to.number(2)
        if kind == "Geom3":
            to.flag(1)


def quarter(k, z=None):
    """A quarter of the circle of radius 1 in homogeneous coordinates, the first one from x to y."""
    c, s = (round(f(k * math.pi / 2)) for f in (math.cos, math.sin))
    rows = []
    for (x, y), w in zip(((1, 0), (1, 1), (0, 1)), (1.0, HALF, 1.0)):
        at = (c * x - s * y, s * x + c * y, *(() if z is None else (z,)))
        rows.append([v * w for v in at] + [w])
    return rows


def rod(to, old=False, heights=(0.0, 1.0, 3.0), version=None, kind="Geom3", stored=False, merged=None,
        rough=0.0):
    """A rod of radius 1 along z that is cut across, so that it has two domains with a face between them, each
    with a wall of four parts. Its corners, edges and faces stand here in an order of their own. ``stored``:
    as in a saved model, its arcs as the curves in which a disc and the wall above it, or below it, meet.
    ``merged``: what stands behind it after a virtual operation, as :func:`as_one` writes it. ``rough``: the
    share by which the splines around its top do not reach out to the circle that they stand for."""
    version = STORED[kind] if stored else version
    draw, levels = Records(to, old), len(heights)
    if merged:
        beginning(to, "Geom3Virtual", STORED["Geom3Virtual"])
        headed(to, kind, version)
    else:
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

    def across(k):
        """An arc in the plane of its disc, from 0 to 1 across it."""
        return [[(x + w) / 2, (y + w) / 2, w] for x, y, w in quarter(k)]

    for a, _ in arcs:
        n, k = divmod(a, 4)
        if stored:                                           # with the wall above, but for the last disc
            high = float(n == levels - 1)
            draw.meeting((n + 1, 4 * (n - int(high)) + levels + k + 1), [across(k)],
                         [(0, high), (1, high)], [quarter(k, heights[n])])
        else:
            arc = quarter(k, heights[n])
            arc[1] = [v * (1 - rough * (n == levels - 1)) for v in arc[1]]
            draw.bezier(arc)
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
    for edge, *_, (what, *given) in uses:
        if stored and edge < len(arcs) and (what == "arc" or given[0][1] == (edge >= 4 * levels - 4)):
            draw.one_of_both(what == "arc", edge + 1)
        elif stored:
            draw.on_surface(*given)
        elif what == "arc":
            draw.spline(across(*given))
        else:
            draw.chain(*given)
    if merged:
        as_one(to, *merged)
    to.number(0)                                             # no attributes


def as_one(to, corners, edges, faces, sides, counts=None):
    """The parts that have a number after a virtual operation, in words, and the domains above and below each
    face."""
    to.number(1)
    to.text("AssocHistoryAttrib")
    to.number(0, 2, 1)
    to.text("VectorInt")
    to.number(3, 7, 8, 9, 0)
    to.text("VirtualTopo")
    to.number(STORED["VirtualTopo"])
    for n, rows in enumerate((corners, edges, faces)):
        if n:
            to.number(0)
        to.number(len(rows))
        for words in rows:
            to.text(words + " ")
    to.number(len(sides), *np.ravel(sides).tolist())
    numbers = [sum(not words.startswith("Igno") for words in rows) for rows in (corners, edges, faces)]
    to.number(0, 0, 0, 4, *(counts or (*numbers, np.max(sides))))


#: The disc inside the rod is ignored, so that it has one domain, and so are the edges between the walls below
#: and above it: these count as one. Their corners stay, as some edge ends there.
WHOLE_ROD = ([f"Real {k}" for k in range(12)],
             [f"Real {k}" for k in (*range(4), *range(8, 20))] + [f"Igno Real {k}" for k in range(4, 8)],
             ["Real 0", "Real 2", *(f"Comp 2 Real {k} 1 Real {k + 4} 1" for k in range(3, 7)), "Igno Real 1"],
             [(1, 0), (0, 1)] + [(0, 1)] * 4)


def frame(to, old=False, stored=False):
    """A plane square with the side 4 around a disc of radius 1, which is the second domain."""
    draw = Records(to, old)
    beginning(to, "Geom2", STORED["Geom2"] if stored else 1 if old else 2)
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

@pytest.mark.parametrize("form", [{}, {"old": True}, {"stored": True}])
@pytest.mark.parametrize("end", ["mphbin", "mphtxt"])
def test_the_measures_of_a_rod(tmp_path, end, form):
    """Discs with the area pi, walls of a quarter of 2 pi times their height, and the volumes with them."""
    path = written(tmp_path / f"rod.{end}", rod, **form)
    assert geometry_file.holds_one(path)
    g, = geometry_file.read(path)
    assert (g.dimension, g.domains, len(g.corners), len(g.edges["ends"]), len(g.faces["surface"])) \
        == (3, 2, 12, 20, 11)
    areas, flux = boundaries.measures(g)
    assert areas == pytest.approx([math.pi] * 3 + [math.pi / 2] * 4 + [math.pi] * 4, rel=1e-7)
    assert boundaries.volumes(g, flux) == pytest.approx([math.pi, 2 * math.pi], rel=1e-7)
    assert flux[:3, :3] == pytest.approx(np.tile([0, 0, math.pi], (3, 1)), abs=1e-7)


@pytest.mark.parametrize("form", [{}, {"old": True}, {"stored": True}])
@pytest.mark.parametrize("end", ["mphbin", "mphtxt"])
def test_the_areas_of_a_drawing(tmp_path, end, form):
    g, = geometry_file.read(written(tmp_path / f"frame.{end}", frame, **form))
    assert (g.dimension, g.domains) == (2, 2)
    areas, _ = boundaries.measures(g)
    assert areas == pytest.approx([16 - math.pi, math.pi], rel=1e-7)


@pytest.mark.parametrize("stored", [False, True])
def test_a_broken_file_is_an_error_that_says_so(tmp_path, stored):
    """Whatever stands in a file: it is an error of the importer, or a geometry. It never asks for more memory
    than the file has bytes for."""
    whole = written(tmp_path / "rod.mphbin", rod, stored=stored).read_bytes()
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
    with pytest.raises(SolidsError, match="version 9 of Geom3, which is not known"):
        geometry_file.read(written(path, rod, version=9))
    with pytest.raises(SolidsError, match="rod.mphbin holds a mesh"):
        geometry_file.read(written(path, rod, kind="Mesh"))
    with pytest.raises(SolidsError, match="an object of the class Geom1"):
        geometry_file.read(written(path, rod, kind="Geom1"))


# -- as bodies, which takes Gmsh ------------------------------------------------------------------

@pytest.mark.parametrize("form", [{}, {"old": True}, {"stored": True}])
@pytest.mark.parametrize("scale", [1.0, 25.4])
def test_a_rod_becomes_solids_with_the_numbers_of_the_file(tmp_path, form, scale):
    pytest.importorskip("gmsh")
    from openem.migrate.solids import Solids

    g, = geometry_file.read(written(tmp_path / "rod.mphbin", rod, **form))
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
def test_parts_that_count_as_one(tmp_path, end):
    """After a virtual operation: the geometry is the one before it, and its parts have other numbers."""
    def read(*rows, **more):
        to = {"mphbin": Binary, "mphtxt": Text}[end]()
        rod(to, stored=True, merged=(*rows, *more.values()))
        (tmp_path / f"rod.{end}").write_bytes(to.out)
        return geometry_file.read(tmp_path / f"rod.{end}")[0]

    g = read(*WHOLE_ROD)
    assert (g.domains, len(g.faces["surface"])) == (2, 11)
    assert g.merged[0] == [(k,) for k in range(12)] and g.merged[1][4:] == [(k,) for k in range(8, 20)]
    assert g.merged[2] == [(0,), (2,), (3, 7), (4, 8), (5, 9), (6, 10)] and g.merged[3] == [(1, 2)]

    corners, edges, faces, sides = WHOLE_ROD
    cut = ["Real 0", "Real 1", *faces[1:-1]]                 # the disc stays, and both domains with it
    for wrong, words in (
            ((corners[:-1], edges, faces, sides), "not those of its geometry"),
            ((corners, edges, [*faces[:-1], "Real 1"], [*sides, (2, 1)]), "do not belong"),
            ((corners, edges, cut, [(1, 0), (2, 1), *sides[1:]]), "do not belong"),
            ((corners, edges, [faces[-1], *faces[:-1]], sides), "where parts that count as one belong"),
            ((corners, edges, [*faces[:2], "Comp 3 Real 3 1 Real 7 1", *faces[3:]], sides), "'Comp 3"),
            ((corners, edges, faces, sides, (12, 16, 6, 2)), "a form that is not known: 2 where 1"),
            ((corners, ["Coll Real 0", *edges[1:]], faces, sides), "'Coll Real 0")):
        with pytest.raises(SolidsError, match=words):
            read(*wrong)


def test_a_rod_whose_edge_is_only_close_to_a_circle(tmp_path):
    """Programs write some curves as splines that keep a tolerance. In a large model that is still a rod."""
    pytest.importorskip("gmsh")
    from openem.migrate import bodies
    from openem.migrate.solids import Solids

    g, = geometry_file.read(written(tmp_path / "rod.mphbin", rod, rough=3e-4))
    with Solids(1.0) as s:
        (_, tag), = boundaries.bodies(s, g).domains[1]
        for far, shape in ((100, "cylinder"), (3, "mesh")):
            around = s.shape([(3, tag), *s.box((far, 0, 0), (1, 1, 1))])
            k = next(k for k, row in enumerate(around.domains) if row["tag"] == tag)
            found, _ = bodies.Cells(around).body(k)
            assert (found["shape"] if found else "mesh") == shape
            top = next(f for f in around.faces if f["center"][2] == pytest.approx(3) and f["measure"] > 2)
            assert 4e-5 < 1 - top["measure"] / math.pi < 1e-4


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


def test_parts_that_count_as_one_in_a_model(tmp_path):
    """The two halves of a rod are one domain, and the two halves of each part of its wall are one face: the
    upper disc is face 2, and a box around the upper half holds no other one."""
    pytest.importorskip("gmsh")
    import test_migrate_comsol as comsol

    def told(faces, domains="1", **more):
        path = written(tmp_path / "rod.mphbin", rod, stored=True, **more)
        out = comsol.read(tmp_path, comsol.start("mm"), comsol.block("blk1", (0, 0, 0), (1, 1, 1)),
                          comsol.within("box1", (-1, -1, 1), (1, 1, 3)),
                          comsol.material("one", f"set(new int[]{{{domains}}})", relpermittivity="2"),
                          comsol.condition("pec2", "PerfectElectricConductor", faces), comsol.study(),
                          partial=True, shapes={"geometry": path})
        return comsol.bare(out.description), next(how for what, _, how in out.report.entries if "pec2" in what)

    want, disc = told("set(new int[]{3})", "1, 2")
    assert disc == "face 3 middle (0, 0, 3) size (2, 2, 0)"
    for faces in ("set(new int[]{2})", 'named("box1")'):
        assert told(faces, merged=WHOLE_ROD) == (want, disc.replace("face 3", "face 2"))
    assert told('named("box1")', "1, 2")[1].count("face") == 6                 # of parts that stand alone
    wall = told("set(new int[]{3})", merged=WHOLE_ROD)[1]
    assert sorted(wall.split("; ")) == ["face 3 middle (0.5, 0.5, 0.5) size (1, 1, 1)",
                                        "face 3 middle (0.5, 0.5, 2) size (1, 1, 2)"]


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


def test_a_drawing_that_a_work_plane_imports(tmp_path):
    """A square with the side 4, 2 mm above the floor of a box, from a file that lies beside the project."""
    pytest.importorskip("gmsh")
    import test_migrate_comsol as comsol

    plane = [*comsol.made(comsol.G, "wp1", "WorkPlane", quickplane="xy", quickz="2"),
             *comsol.made(comsol.G + '.feature("wp1").geom()', "imp1", "Import", filename="frame.mphbin")]
    parts = (comsol.start("mm"), comsol.block("blk1", (-5, -5, 0), (5, 5, 5)), plane,
             comsol.within("sheet", (-2, -2, 2), (2, 2, 2)), comsol.material("air", "all()", relpermittivity="1"),
             comsol.condition("pec2", "PerfectElectricConductor", 'named("sheet")'), comsol.study())
    with pytest.raises(comsol.ComsolError, match="'frame.mphbin', which is not beside.*--shape wp1=FILE"):
        comsol.read(tmp_path, *parts, partial=True)
    written(tmp_path / "frame.mphbin", frame)
    metal = [o for o in comsol.read(tmp_path, *parts, partial=True).description["objects"]
             if o["material"] == "pec"]
    assert [(o["shape"], o["center"], o["size"]) for o in metal] == [("box", [0, 0, 2], [4, 4, 0])]


def test_a_drawing_goes_into_a_plane_and_a_body_into_space(tmp_path):
    pytest.importorskip("gmsh")
    import test_migrate_comsol as comsol

    written(tmp_path / "frame.mphbin", frame)
    with pytest.raises(comsol.ComsolError, match="a geometry of 2 dimensions, and it goes into one of 3"):
        comsol.read(tmp_path, comsol.start("mm"),
                    comsol.made(comsol.G, "imp1", "Import", filename="frame.mphbin"), comsol.study())
