# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The finished geometry of a COMSOL model from the mesh that COMSOL exports as text. The meshes are made here,
in the three versions of the format that its description gives; nothing of this takes Gmsh."""

import numpy as np
import pytest

from openem import migrate
from openem.migrate import mesh_file
from openem.migrate.solids import SolidsError

HEX = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 4, 5), (2, 3, 6, 7), (0, 2, 4, 6), (1, 3, 5, 7))


def grid(shape):
    """The hexahedra of a grid of points with this many along each axis, in the order of the format."""
    at = np.arange(np.prod(shape)).reshape(shape)
    return np.stack([at[i:at.shape[0] - 1 + i, j:at.shape[1] - 1 + j, k:at.shape[2] - 1 + k].ravel()
                     for k in (0, 1) for j in (0, 1) for i in (0, 1)], axis=1)


def parts(points, hexes, domain, group, sharp=30.0):
    """Faces, edges and corners of a mesh of hexahedra as COMSOL has them: ``group(middle)`` tells apart the
    faces that bend into each other. Faces part where the domains, the group or the direction change, edges
    where faces meet, and corners where edges do."""
    rows = np.concatenate([hexes[:, f] for f in HEX])
    inside, of = np.tile(points[hexes].mean(axis=1), (6, 1)), np.tile(domain, 6)
    kept = {}
    for row, middle, d in zip(rows.tolist(), inside, of.tolist()):
        kept.setdefault(tuple(sorted(row)), (row, []))[1].append(d)
    quads = [(row, tuple(sorted(d))) for row, d in kept.values() if len(d) == 1 or d[0] != d[1]]
    faces, kinds = {}, []
    for row, d in quads:
        p = points[row]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        kinds.append((d, group(p.mean(axis=0), n / np.linalg.norm(n))))
        faces.setdefault(kinds[-1], len(faces))
    sides = {}
    for (row, _), kind in zip(quads, kinds):
        for a, b in ((0, 1), (1, 3), (2, 3), (0, 2)):
            sides.setdefault((min(row[a], row[b]), max(row[a], row[b])), []).append(faces[kind])
    lines = {pair: tuple(sorted(f)) for pair, f in sides.items() if len(set(f)) > 1}
    beside = {}
    for (a, b), kind in lines.items():
        beside.setdefault(a, []).append(kind)
        beside.setdefault(b, []).append(kind)
    corners = sorted(p for p, k in beside.items() if len(k) != 2 or k[0] != k[1])
    edges = {}                                               # parts of one kind that hang together
    for pair in lines:
        if pair in edges:
            continue
        todo, number = [pair], len(set(edges.values()))
        while todo:
            here = todo.pop()
            edges[here] = number
            for other in lines:
                if other not in edges and lines[other] == lines[pair] and set(other) & set(here) - set(corners):
                    todo.append(other)
    return {
        "vtx": ([[c] for c in corners], list(range(len(corners)))),
        "edg": ([list(p) for p in edges], list(edges.values())),
        "quad": ([row for row, _ in quads], [faces[k] for k in kinds]),
        "hex": (hexes.tolist(), domain.tolist())}


def text(points, elements, version=8, selections=()) -> str:
    """A file as the description of the format has it."""
    tags = ["mesh1", *(f"mesh1_sel{i + 1}" for i in range(len(selections)))]
    out = ["# Created by COMSOL Multiphysics.", "", "# Major & minor version", "0 1", f"{len(tags)} # number of tags",
           "# Tags", *(f"{len(t)} {t}" for t in tags), f"{len(tags)} # number of types", "# Types",
           *["3 obj"] * len(tags), "", "# --------- Object 0 ----------", "", "0 0 1", "4 Mesh # class",
           f"{version} # version", "3 # sdim"]
    if version == 8:
        faces = 1 + max(elements["quad"][1])
        out += ["# Include geometric model", "1", "# Geometric model",
                "4 # Number of geometric entities per dimension", "0", "0", "0", "0", "1 # Voids are labeled",
                "0 # Number of finite voids", f"{faces} # Up and down domains for boundaries", *["0 1"] * faces,
                "0 # Isolated edges in domains", "0 # Isolated vertices in domains", "# Mesh data"]
    out += [f"{len(points)} # number of mesh vertices"]
    if version < 8:
        out += ["0 # lowest mesh vertex index"]
    out += ["", "# Mesh vertex coordinates", *(" ".join(repr(float(v)) for v in p) + " " for p in points), "",
            f"{len(elements)} # number of element types"]
    for n, (name, (rows, entities)) in enumerate(elements.items()):
        out += ["", f"# Type #{n}", "", f"{len(name)} {name} # type name", "", "",
                f"{len(rows[0])} # number of vertices per element", f"{len(rows)} # number of elements",
                "# Elements", *(" ".join(map(str, r)) + " " for r in rows), "",
                f"{len(entities)} # number of geometric entity indices", "# Geometric entity indices",
                *(f"{e} " for e in entities)]
    for n, (label, dimension, which) in enumerate(selections):
        out += ["", f"# --------- Object {n + 1} ----------", "", "0 0 1", "9 Selection # class", "0 # Version",
                f"{len(label)} {label} # Label", "5 mesh1 # Geometry/mesh tag", f"{dimension} # Dimension",
                f"{len(which)} # Number of entities", "# Entities", *map(str, which)]
    return "\n".join(out) + "\n"


def flat(middle, n):
    """Faces of a box: by their direction and height."""
    axis = int(np.abs(n).argmax())
    return axis, round(float(middle[axis]), 9)


def slab():
    """A box of 30 x 20 x 12 whose lowest 3 are domain 1."""
    x, y, z = np.linspace(0, 30, 4), np.linspace(0, 20, 3), np.array([0, 3, 7.5, 12])
    points = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)
    hexes = grid((4, 3, 4))
    domain = np.where(points[hexes].mean(axis=1)[:, 2] < 3, 1, 2)
    return points, parts(points, hexes, domain, flat)


def drum(radius=5.0, height=8.0, around=24, outside=None):
    """A cylinder in a ring: a square grid in the middle bent into a circle would take more code, so the axis
    is a hole, filled by a second, thin cylinder of its own domain."""
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)
    rings = [0.5, radius / 2, radius, *([outside] if outside else [])]
    levels = np.linspace(0, height, 3)
    points = np.array([[r * np.cos(t), r * np.sin(t), z] for r in rings for t in turn for z in levels])

    def at(r, t, z):
        return (r * around + t % around) * len(levels) + z
    hexes = np.array([[at(r + i, t + j, z + k) for k in (0, 1) for j in (0, 1) for i in (0, 1)]
                      for r in range(len(rings) - 1) for t in range(around) for z in range(len(levels) - 1)])
    middle = points[hexes].mean(axis=1)
    domain = np.where(np.hypot(*middle[:, :2].T) < radius, 1, 2)

    def group(at, n):
        if abs(n[2]) > 0.9:
            return "flat", round(float(at[2]), 9)
        quarter = int(np.floor(np.degrees(np.arctan2(at[1], at[0])) / 90))
        return round(float(np.hypot(*at[:2])), 1), quarter
    return points, parts(points, hexes, domain, group)


def surfaces(made, tmp_path, **how):
    path = tmp_path / "mesh.mphtxt"
    path.write_text(text(*made, **how), encoding="utf-8")
    mesh, groups = mesh_file.read(path)
    return mesh_file.Surfaces(mesh), groups


@pytest.mark.parametrize("version", [1, 4, 8])
def test_two_boxes(tmp_path, version):
    s, _ = surfaces(slab(), tmp_path, version=version)
    shape = s.shape
    assert (len(shape.corners), len(shape.edges), len(shape.faces), len(shape.domains)) == (12, 20, 11, 2)
    assert np.allclose([d["measure"] for d in shape.domains], [1800, 5400], rtol=1e-13)
    assert {f["form"] for f in shape.faces} == {"Plane"} and {e["form"] for e in shape.edges} == {"Line"}
    assert s.numbers[3] == [0, 1]
    between = [k for k, d in shape.sides().items() if sorted(d) == [0, 1]]
    assert len(between) == 1 and np.allclose(shape.faces[between[0]]["center"], [15, 10, 3])
    assert np.isclose(shape.faces[between[0]]["measure"], 600)


def test_round_things_are_exact_again(tmp_path):
    """24 points around: a polygon through them is 1.1 % smaller than the circle."""
    s, _ = surfaces(drum(outside=9.0), tmp_path)
    shape = s.shape
    want = [np.pi * (25 - 0.25) * 8, np.pi * (81 - 25) * 8]
    assert np.allclose([d["measure"] for d in shape.domains], want, rtol=1e-10)
    bent = [f for f in shape.faces if f["form"] == "Cylinder"]
    assert len(bent) == 12
    assert np.allclose(sorted({round(f["measure"], 6) for f in bent}), np.pi / 2 * 8 * np.array([0.5, 5, 9]))
    assert np.isclose(max(f["measure"] for f in shape.faces if f["form"] == "Plane"), np.pi * (81 - 25))
    arcs = [e for e in shape.edges if e["form"] == "Circle"]
    assert arcs and all(np.allclose(np.hypot(*np.array(e["points"])[:, :2].T),
                                    np.hypot(*e["points"][0][:2])) for e in arcs)


def test_a_ball_is_exact_again(tmp_path):
    """A box of 8 cells a side whose points were pulled onto a sphere, around a smaller one."""
    n, r = 8, 4.0
    u = np.tan(np.linspace(-np.pi / 4, np.pi / 4, n + 1))
    points, rows, of = [], [], []
    place = {}

    def at(p):
        key = tuple(np.round(p, 9))
        if key not in place:
            place[key] = len(points)
            points.append(p)
        return place[key]
    for axis in range(3):
        for side in (-1, 1):
            for i in range(n):
                for j in range(n):
                    out = []
                    for radius in (r, 7.0):
                        for b in (j, j + 1):
                            for a in (i, i + 1):
                                p = np.empty(3)
                                p[axis], p[axis - 2], p[axis - 1] = side, u[a], u[b]
                                out.append(at(radius * p / np.linalg.norm(p)))
                    rows.append(out)
                    of.append(1)
    made = np.array(points), parts(np.array(points), np.array(rows), np.array(of), lambda m, normal: (
        round(float(np.linalg.norm(m))) > 5, *np.sign(np.round(m, 6)).tolist()))
    s, _ = surfaces(made, tmp_path)
    assert {f["form"] for f in s.shape.faces} == {"Sphere"}
    assert np.allclose(s.shape.domains[0]["measure"], 4 / 3 * np.pi * (343 - 64), rtol=1e-9)


def second(points, elements, onto):
    """The same mesh in elements of second order, whose points between the corners ``onto`` puts in place."""
    points, place = [*points], {}

    def between(*ids):
        key = tuple(sorted(ids))
        if key not in place:
            place[key] = len(points)
            points.append(onto(np.array([points[i] for i in ids])))
        return place[key]
    after = {"edg": ((0, 1),), "quad": ((0, 1), (0, 2), (0, 1, 2, 3), (1, 3), (2, 3)),
             "hex": ((0, 1), (0, 2), (0, 1, 2, 3), (1, 3), (2, 3), (0, 4), (0, 1, 4, 5), (1, 5), (0, 2, 4, 6),
                     tuple(range(8)), (1, 3, 5, 7), (2, 6), (2, 3, 6, 7), (3, 7), (4, 5), (4, 6), (4, 5, 6, 7),
                     (5, 7), (6, 7))}
    out = {"vtx": elements["vtx"]}
    for name, parts_of in after.items():
        rows, entities = elements[name]
        out[name + "2"] = [[*r, *(between(*(r[i] for i in q)) for q in parts_of)] for r in rows], entities
    return np.array(points), out


def test_elements_of_second_order_follow_a_surface_that_is_not_round(tmp_path):
    """An elliptic cylinder in a ring, from 24 elements around."""
    wide = np.array([1.3, 1, 1])
    points, elements = drum(outside=9.0)

    def onto(p):
        p = p / wide
        middle = p.mean(axis=0)
        middle[:2] *= np.hypot(*p[:, :2].T).mean() / np.hypot(*middle[:2])
        return middle * wide
    coarse, _ = surfaces((points * wide, elements), tmp_path)
    fine, _ = surfaces(second(points * wide, elements, onto), tmp_path, version=4)
    assert len(fine.shape.faces) == len(coarse.shape.faces) and len(fine.shape.edges) == len(coarse.shape.edges)
    want = 1.3 * np.pi * np.array([(25 - 0.25) * 8, (81 - 25) * 8])
    off = [np.abs(np.array([d["measure"] for d in s.shape.domains]) / want - 1).max() for s in (coarse, fine)]
    polygon = 1 - np.sin(2 * np.pi / 24) / (2 * np.pi / 24)  # what a circle loses as a polygon of 24 corners
    assert off[0] == pytest.approx(polygon, rel=0.05) and off[1] == pytest.approx(polygon / 4, rel=0.05)


def test_what_it_tells_about_faces(tmp_path):
    s, _ = surfaces(slab(), tmp_path)
    shape = s.shape
    low = next(k for k, f in enumerate(shape.faces) if np.allclose(f["center"], [15, 10, 0]))
    high = next(k for k, f in enumerate(shape.faces) if np.allclose(f["center"], [15, 10, 12]))
    assert np.isclose(s.apart(shape, [low], [high]), 12)
    assert s.holds(shape, low, [4.2, 17, 0], 1e-6) and not s.holds(shape, low, [4.2, 17, 0.1], 1e-6)
    assert not s.holds(shape, low, [31, 17, 0], 1e-6)


def test_files_that_are_not_complete(tmp_path):
    points, elements = slab()
    with pytest.raises(SolidsError, match="no edge elements"):
        surfaces((points, {k: v for k, v in elements.items() if k != "edg"}), tmp_path)
    whole = text(points, elements)
    (tmp_path / "half.mphtxt").write_text(whole[:len(whole) // 2])
    with pytest.raises(SolidsError, match="ends too early|length that it states"):
        mesh_file.read(tmp_path / "half.mphtxt")
    (tmp_path / "other.mphtxt").write_text("solid body\n")
    with pytest.raises(SolidsError):
        mesh_file.read(tmp_path / "other.mphtxt")


MODEL = '''
public class slab {
  public static Model run() {
    Model model = ModelUtil.create("Model");
    model.component().create("comp1", true);
    model.component("comp1").geom().create("geom1", 3);
    model.component("comp1").geom("geom1").lengthUnit("mm");
    model.component("comp1").geom("geom1").create("imp1", "Import");
    model.component("comp1").geom("geom1").feature("imp1").set("filename", "body.mphbin");
    model.component("comp1").geom("geom1").selection().create("csel1", "CumulativeSelection");
    model.component("comp1").geom("geom1").selection("csel1").label("Board of the model");
    model.component("comp1").geom("geom1").run();
    model.component("comp1").material().create("mat1", "Common");
    model.component("comp1").material("mat1").propertyGroup("def").set("relpermittivity", "1");
    model.component("comp1").material("mat1").propertyGroup("def").set("relpermeability", "1");
    model.component("comp1").material("mat1").propertyGroup("def").set("electricconductivity", "0");
    model.component("comp1").material().create("mat2", "Common");
    model.component("comp1").material("mat2").selection().named("geom1_csel1_dom");
    model.component("comp1").material("mat2").propertyGroup("def").set("relpermittivity", "4.5");
    model.component("comp1").material("mat2").propertyGroup("def").set("relpermeability", "1");
    model.component("comp1").material("mat2").propertyGroup("def").set("electricconductivity", "0");
    model.component("comp1").physics().create("emw", "ElectromagneticWaves", "geom1");
    model.study().create("std1");
    model.study("std1").create("eig", "Eigenfrequency");
    model.study("std1").feature("eig").set("neigs", 3);
    model.study("std1").feature("eig").set("shift", "5[GHz]");
    model.sol().create("sol1");
    model.sol("sol1").study("std1");
    model.sol("sol1").runAll();
    return model;
  }
}
'''


def test_a_model_with_a_brought_geometry(tmp_path):
    """The bodies come from a file that only COMSOL reads, and the material lies on a selection that the
    geometry made: the mesh has both."""
    (tmp_path / "slab.java").write_text(MODEL)
    path = tmp_path / "mesh.mphtxt"
    path.write_text(text(*slab(), selections=[("Board of the model", 3, [1]), ("Other", 2, [0, 4])]))
    out = migrate.read(tmp_path / "slab.java", shapes={"geometry": str(path)}).description
    assert [(o["shape"], o["material"]) for o in out["objects"]] == [("box", "mat2")]
    assert np.allclose(out["objects"][0]["size"], [30, 20, 3])
    assert np.allclose(out["domain"]["size"], [30, 20, 12])
    assert out["materials"]["mat2"]["permittivity"] == 4.5 and "resonances" in out


def test_the_title_and_whose_numbers_they_are(tmp_path):
    (tmp_path / "slab.java").write_text(MODEL.replace(
        "    return model;", '    model.title("A board in a box");\n    return model;').replace(
        'selection().named("geom1_csel1_dom")', "selection().set(1)"))
    (tmp_path / "mesh.mphtxt").write_text(text(*slab()))
    out = migrate.read(tmp_path / "slab.java", shapes={"geometry": str(tmp_path / "mesh.mphtxt")})
    assert out.description["title"] == "A board in a box"
    assert "numbers of its parts are those of the mesh" in str(out.report) and "a rule of its own" not in str(out.report)


def test_a_round_cavity_from_its_mesh(tmp_path):
    """The space beside a model that does not fill its box is a conductor below everything else."""
    (tmp_path / "slab.java").write_text(MODEL.replace('selection().named("geom1_csel1_dom")', "selection().set(2)"))
    path = tmp_path / "mesh.mphtxt"
    path.write_text(text(*drum(outside=9.0)))
    out = migrate.read(tmp_path / "slab.java", shapes={"geometry": str(path)}).description
    kinds = [(o["shape"], o["material"]) for o in out["objects"]]
    assert kinds == [("box", "pec"), ("polygon", "mat2"), ("polygon", "air")]
    ring = out["objects"][1]
    assert np.allclose(np.linalg.norm(ring["vertices"], axis=1), 9) and np.allclose(ring["range"], [0, 8])
    assert np.allclose(np.linalg.norm(ring["holes"][0], axis=1), 5) and len(ring["vertices"]) == 180
