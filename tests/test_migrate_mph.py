# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""COMSOL models in the program's own format. The files are written here, from the tree of the same model as a
Java file: both have to become the same description."""

import struct
import zipfile
from xml.etree.ElementTree import Element, SubElement, tostring

import pytest

from openem.migrate import files, mph
from openem.migrate.expressions import Names
from openem.migrate.java import calls
from openem.migrate.mph import MphError
from openem.migrate.tree import Chosen, grow
from test_migrate import wrap

LISTS = {v: k for k, v in mph.LISTS.items()} | {"geom": "GeomList", "study": "StudyList"}
BELOW = {"physics": "PhysicsFeatureList", "study": "StudyFeatureList", "geom": "GeomFeatureList"}


# -- a model as COMSOL saves it ------------------------------------------------------------------

def quoted(values) -> str:
    """``n,'a','b'``"""
    return ",".join([str(len(values)), *("'" + str(v).replace(",", "\\,").replace("|", "\\|") + "'"
                                         for v in values)])


def matrix(value) -> str:
    """``rows|n,'a','b'|...``; a list is a column."""
    rows = value if isinstance(value, list) else [value]
    rows = [row if isinstance(row, list) else [row] for row in rows]
    return "|".join([str(len(rows)), *map(quoted, rows)])


def entities(chosen, dimension, numbers) -> dict:
    """What stands in an ``explicit`` element: nothing besides the dimension for a selection of everything."""
    dimension = dimension if chosen.dimension is None else chosen.dimension
    if chosen.every:
        return {"dim": str(dimension)}
    found = numbers(chosen, dimension)
    return {"dim": str(dimension), "entities": ",".join(map(str, (len(found), *found)))}


def selection(to, name, chosen, dimension, numbers) -> Element:
    e = SubElement(to, name, selType="GEOMDIM", flags=str(16 * chosen.every + 256 * chosen.voids))
    if chosen.named:
        SubElement(e, "named").text = f"/selection/{chosen.named}"
    else:
        SubElement(e, "explicit", entities(chosen, dimension, numbers))
    return e


def feature(to, node, numbers, plain=True, space=3) -> Element:
    """``plain``: the settings of a feature of the physics, where yes and no are 1 and 0. ``space``: the
    dimension of the model."""
    e = SubElement(to, "Feature", tag=node.tag, op=node.type, name=node.label)
    if not node.active:
        SubElement(e, "entityFlags").text = "NOREMOVE|DISABLED"
    for k, v in node.settings.items():
        if plain:
            SubElement(e, "param", param=k, value=matrix({True: "1", False: "0"}.get(v, v)
                                                         if isinstance(v, bool) else v))
        elif isinstance(v, bool):
            SubElement(e, "propertyValue", name=f"p:{k}", value="on" if v else "off")
        else:
            SubElement(e, "propertyValue", name=f"p:{k}", valueMatrix=matrix(v))
    if (chosen := node.selections.get("")) is not None:
        selection(e, "selection", chosen, node.dimension or space, numbers)
    for name in node.selections.keys() - {""} if plain else ():
        more = selection(e, "extraSelections", node.selections[name], space - 1, numbers)
        SubElement(more, "selectionName").text = name
    return e


def steps(to, node, numbers) -> None:
    """The steps of a geometry, with the objects that they work on."""
    below = SubElement(to, "GeomFeatureList")
    for f in node.all("feature").values():
        e = feature(below, f, numbers, False)
        SubElement(e, "propertyValue", name="p:never", value="set")
        SubElement(e, "NodeDefaultValues").text = quoted(["p:never"])
        for name, chosen in f.selections.items():
            p = SubElement(SubElement(e, "propertyValue", name=f"p:{name}"), "Selection")
            for item in chosen.items:
                SubElement(p, "object", geom=f"/geom/geom1/feature/{item}/geom/{item}")
        for plane in f.all("plane").values():
            steps(SubElement(e, "GeomSequence"), plane, numbers)


def document(*lines, stored="", counts="0,0,0,0", found=None) -> Element:
    """The tree of a Java file as the XML of COMSOL. ``stored``: the member with the finished geometry, and
    ``counts`` how many corners, edges, faces and domains it has. ``found``: what its selections hold."""
    from openem.migrate.comsol_geometry import building
    from openem.migrate.comsol_selections import Selections
    model, _, _ = grow(calls(wrap(*lines)), 0)
    component, = model.all("component").values()
    geom, = component.all("geom").values()
    space = geom.dimension

    root = Element("Model", name="model.mph")
    SubElement(SubElement(root, "ModelNodeList"), "ModelNode", tag=component.tag)
    given = SubElement(root, "ModelParam")
    for values in model.all("param").values():
        for k, v in values.settings.items():
            SubElement(given, "expressions", name=k, expr=str(v))
    SubElement(root, "Results").append(Element("Anything", tag="pg1"))

    def write(numbers) -> None:
        for kind, name in LISTS.items():
            under = SubElement(root, name, tag=kind)
            for owner in (model, component):
                for node in owner.all(kind).values():
                    e = feature(under, node, numbers, kind == "physics", space)
                    if kind == "physics":                    # it names its geometry, and not its component
                        SubElement(e, "geom").text = f"/geom/{geom.tag}"
                    elif owner is component:
                        SubElement(e, "storedParent").text = f"/modelNode/{component.tag}"
                    if kind == "selection":
                        chosen = Chosen(numbers(Chosen(named=node.tag), space), dimension=of_dimension(node))
                        selection(e, "outputSelection", chosen, space, lambda c, _: c.items)
                    below = SubElement(e, BELOW.get(kind, "Nothing"))
                    for f in node.all("feature").values() if kind in ("physics", "study") else ():
                        feature(below, f, numbers, kind == "physics", space)
                    if kind == "physics":
                        first = SubElement(below, "Feature", tag="init1", op="init", name="Initial Values 1")
                        SubElement(first, "default").text = "true"
                    if kind == "material":
                        groups = SubElement(e, "MaterialModelList")
                        for g in node.all("propertyGroup").values():
                            feature(groups, g, numbers, space=space)
                    if kind == "geom":
                        for k, v in node.extra:
                            SubElement(e, k).text = str(v[0])
                        SubElement(e, "sdim").text = str(node.dimension)
                        e.remove(below)
                        steps(e, node, numbers)
                        native = SubElement(e, "GeomNative")
                        SubElement(native, "numEntities").text = counts
                        if stored:
                            SubElement(native, "geom", {"class": "GEOMETRY", "resource": stored})

    def of_dimension(node) -> int:
        return int(node.settings.get("entitydim", space))

    if stored:
        write(lambda chosen, _: (found or {}).get(chosen.named, chosen.items))
        return root
    with building(geom, model, Names()) as (built, _):
        found = Selections(built, component, Names())

        def numbers(chosen, dimension) -> list:
            if chosen.named:
                dimension = of_dimension(component.all("selection")[chosen.named])
            places = found.of(chosen, dimension)
            order = built.numbers[dimension]
            return [n for n, place in enumerate(order, 1) if place in places]

        write(numbers)
    return root


def saved(path, root, members=None, about='<modelInfo title="A model" passwordProtection="off"/>', **how):
    """The archive with the model in it, and others."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("fileversion", "2092:COMSOL 6.4.0.390")
        if root is not None:
            z.writestr("dmodel.xml", root if isinstance(root, (str, bytes)) else tostring(root))
        z.writestr("modelinfo.xml", about)
        for name, data in (members or {}).items():
            z.writestr(name, data)
    return path


@pytest.fixture
def comsol():
    pytest.importorskip("gmsh")
    import test_migrate_comsol
    return test_migrate_comsol


# -- whole models --------------------------------------------------------------------------------

def test_the_same_model_as_from_a_java_file(tmp_path, comsol):
    """A strip on a board with two ports, without a finished geometry: its steps are carried out."""
    lines = [x for part in comsol.line() for x in part]
    want = comsol.read(tmp_path, lines)
    have = comsol.migrate.read(saved(tmp_path / "model.mph", document(*lines)))
    assert comsol.bare(have.description) == comsol.bare(want.description)
    assert have.description["ports"] and have.description["title"] == "A model"


def test_the_finished_geometry_of_a_file(tmp_path, comsol):
    """The numbers of the parts are those of the geometry in the file, in which the upper disc is face 3."""
    import test_migrate_geometry as drawn
    to = drawn.Binary()
    drawn.rod(to, stored=True)
    path = tmp_path / "rod.mphbin"
    path.write_bytes(to.out)
    lines = [*comsol.start("mm"), *comsol.block("blk1", (0, 0, 0), (1, 1, 1)),
             *comsol.material("one", "set(new int[]{1})", relpermittivity="2"),
             *comsol.material("two", "set(new int[]{2})", relpermittivity="3"),
             *comsol.condition("pec2", "PerfectElectricConductor", "set(new int[]{3})"), *comsol.study()]
    want = comsol.read(tmp_path, lines, partial=True, shapes={"geometry": path})
    root = document(*lines, stored="geometry1.mphbin", counts="12,20,11,2")
    SubElement(root.find("GeomList/*/GeomFeatureList/*"), "buildStatus").text = "BUILT"
    for last in (True, False):
        sequence = root.find("GeomList/*")
        SubElement(sequence, "finGeomBuilt").text = "true" if last else "false"
        if not last:
            sequence.remove(sequence.find("finGeomBuilt"))
        made = saved(tmp_path / "model.mph", root, {"geometry1.mphbin": to.out})
        have = comsol.migrate.read(made, partial=True)
        assert comsol.bare(have.description) == comsol.bare(want.description)
        assert ("but not the whole again" in str(have.report)) != last
    root.find("GeomList/*/GeomNative/geom").set("class", "OTHER")      # of another kernel: from its steps
    with pytest.raises(comsol.ComsolError, match="number [23] of dimension 3"):
        comsol.migrate.read(saved(tmp_path / "model.mph", root, {"geometry1.mphbin": b""}), partial=True)


def swept(comsol, tmp_path, now="6[mm]", sweep="range(10, -2, 4)", built="0.004|0.004", step=None,
          status="EDITED", disc=2, held=True) -> tuple:
    """A square with a disc of radius 1 in it, whose side was swept and is ``now`` in the parameters: as a
    Java file and as a saved model. That one holds the geometry with the side 4, and next to the square the
    numbers that it was built with. ``step``: the type of the square's step, if it is to be another one.
    ``disc``: the number of the domain that the selection of the disc has found. ``held``: whether the file
    has the finished geometry."""
    import test_migrate_geometry as drawn
    to = drawn.Binary()
    drawn.frame(to, stored=True)
    lines = [f'model.param().set("w", "{now}");', *comsol.drawing(
                 comsol.made(comsol.G, "r1", "Rectangle", size=["w", "w"], base="center"),
                 comsol.made(comsol.G, "c1", "Circle", r="1")),
             *(x for x in comsol.within("middle", (-1.5, -1.5, 0), (1.5, 1.5, 0), 2) if '"zm' not in x),
             *comsol.material("one", "set(new int[]{1})", relpermittivity="2"),
             *comsol.material("two", 'named("middle")', relpermittivity="3"), *comsol.study(),
             'model.study("std1").create("param", "Parametric");',
             *(f'model.study("std1").feature("param").set("{k}", new String[]{{"{v}"}});'
               for k, v in (("pname", "w"), ("plistarr", sweep), ("punit", "mm")))]
    root = document(*lines, stored="geometry1.mphbin", counts="8,8,2", found={"middle": [disc]})
    if not held:
        native = root.find("GeomList/*/GeomNative")
        native.remove(native.find("geom"))
    for f in root.find("GeomList/*/GeomFeatureList"):
        SubElement(f, "buildStatus").text = "BUILT"
    square = root.find("GeomList/*/GeomFeatureList/*")
    SubElement(square, "status").text = status
    SubElement(square, "key").text = f"true[deg]typesolidsize{built}|basecenterrot0.0layerleftoff"
    if step:
        square.set("op", step)
    return lines, saved(tmp_path / "model.mph", root, {"geometry1.mphbin": to.out})


@pytest.mark.parametrize("sweep", ["range(10, -2, 4)", "1 2 3"])
def test_a_geometry_that_a_sweep_left_is_drawn_again(tmp_path, comsol, sweep):
    """COMSOL saves the geometry of the last value and the parameters as they were. The old numbers come from
    the end of the sweep or, where it says nothing, from the step. Rules of selections are followed again, and
    what they found before does not count."""
    lines, path = swept(comsol, tmp_path, sweep=sweep, disc=1)
    want = comsol.read(tmp_path, lines, partial=True)
    have = comsol.migrate.read(path, partial=True)
    assert comsol.bare(have.description) == comsol.bare(want.description)
    box, disc = have.description["domain"], have.description["objects"][-1]
    assert box["size"][:2] == [6, 6] and disc["material"] == comsol.named(have.description, "two")["material"]
    told = str(have.report)
    assert "r1 was built with size = 0.004, 0.004, and the parameters now give 0.006, 0.006" in told
    assert "With the old numbers the same steps give the geometry in the file" in told


def test_a_saved_geometry_that_is_right_is_taken(tmp_path, comsol):
    """Its numbers are those of the parameters, in meters or in the unit of the drawing."""
    for built in ("0.006|0.006", "6.0|6.000000000000001"):
        have = comsol.migrate.read(swept(comsol, tmp_path, built=built, status="BUILT")[1], partial=True)
        assert have.description["domain"]["size"][:2] == [4, 4]          # it is this one by its file alone
        assert "was built with" not in str(have.report) and "one that COMSOL saved" in str(have.report)


@pytest.mark.parametrize("model, why", [
    ({"step": "Thicken"}, "Its steps could not be carried out here: .*Thicken"),
    ({"built": "0.005|0.005", "sweep": "5"}, "do not give the geometry in the file: number 1 of its domains"),
    ({"now": "1[mm]"}, "its parts are counted in another way")])
def test_a_geometry_that_a_sweep_left_and_that_cannot_be_drawn_again(tmp_path, comsol, model, why):
    """Its steps are not all known here, they do not give what COMSOL has, or the disc around a small square
    is its first domain, which was the second one: selections by number would mean the other."""
    _, path = swept(comsol, tmp_path, **model)
    with pytest.raises(comsol.ComsolError, match="the geometry saved with the model is not that of its para"
                       f"meters.* r1 was built .*Build All in COMSOL and save the model again.*{why}"):
        comsol.migrate.read(path)


def test_steps_with_other_numbers_and_no_finished_geometry(tmp_path, comsol):
    """The selections by number still go by the geometry that the steps gave with the old numbers."""
    lines, path = swept(comsol, tmp_path, held=False)
    want, have = comsol.read(tmp_path, lines, partial=True), comsol.migrate.read(path, partial=True)
    assert comsol.bare(have.description) == comsol.bare(want.description)
    assert "With the old numbers every part has the same number" in str(have.report)
    with pytest.raises(comsol.ComsolError, match="its parts are counted in another way"):
        comsol.migrate.read(swept(comsol, tmp_path, now="1[mm]", held=False)[1])


def test_a_copy_that_does_not_say_what_becomes_of_the_original(tmp_path, comsol):
    """A saved model leaves out what is the default of the program, where a Java file says it: a copy then
    takes the place of the original."""
    def lines(**more):
        return [x for part in (
            comsol.start(), comsol.block("blk1", (0, 0, 0), (9, 5, 5)),
            comsol.block("blk2", (1, 1, 1), (2, 2, 2)),
            comsol.made(comsol.G, "copy1", "Copy", displx="4", **more),
            [f'{comsol.G}.feature("copy1").selection("input").set("blk2");'],
            comsol.material("air", "all()", relpermittivity="1"),
            comsol.material("glass", "set(new int[]{2})", relpermittivity="2"), comsol.study()) for x in part]
    want = comsol.read(tmp_path, lines(keep=False), partial=True).description
    have = comsol.migrate.read(saved(tmp_path / "model.mph", document(*lines())), partial=True).description
    assert comsol.bare(have) == comsol.bare(want)
    assert [o["center"] for o in have["objects"]] == [[5.5, 1.5, 1.5]]


@pytest.mark.parametrize("side, direction", [(3, "+"), (4, "-")])
def test_the_side_that_a_wave_comes_from(tmp_path, comsol, side, direction):
    """It is a further selection of the feature, beside the one of its domains."""
    lines = [x for part in (
        comsol.start(), comsol.block("blk1", (0, 0, 0), (8, 8, 30)),
        comsol.material("air", "all()", relpermittivity="1"),
        comsol.made(comsol.E, "ps1", "PeriodicStructure"),
        [f'{comsol.E}.feature("ps1").selection("excitedPortSelection").set({side});'],
        comsol.study()) for x in part]
    have = comsol.migrate.read(saved(tmp_path / "model.mph", document(*lines))).description
    assert have["sources"][0]["direction"] == direction
    assert comsol.bare(have) == comsol.bare(comsol.read(tmp_path, lines).description)


def test_an_index_that_a_search_for_modes_does_not_use():
    """The file holds the index, and says by a list of names alone that the search for it is left off."""
    def read(value, left):
        e = Element("StudyFeature", tag="mode", op="ModeAnalysis")
        for k, v in (("shift", "1"), ("shiftactive", value)):
            SubElement(e, "propertyValue", name=f"p:{k}", value=v)
        SubElement(e, "NodeDefaultValues").text = quoted(left)
        return mph._feature(e, "feature").settings

    assert read("off", ["p:neigs", "p:shiftactive"]) == {"shift": "1", "shiftactive": False}
    assert read("on", ["p:neigs"]) == {"shift": "1", "shiftactive": True}


def test_which_study_is_meant(tmp_path):
    root = Element("Model")
    SubElement(root, "ModelNodeList")
    studies = SubElement(root, "StudyList")
    for tag in ("std1", "std2"):
        below = SubElement(SubElement(studies, "Study", tag=tag), "StudyFeatureList")
        e = SubElement(below, "StudyFeature", tag="freq", op="Frequency")
        SubElement(e, "propertyValue", name="p:activate", valueMatrix=matrix(["emw", "off", "ht", "on"]))
    path = saved(tmp_path / "two.mph", root)
    for study, tag in ((1, "std1"), (2, "std2"), (0, "std2")):
        model, count, _ = mph.grow(path, study)
        assert (model.solved, count) == (tag, 2)
    assert model.all("study")["std1"].all("feature")["freq"].extra == [
        ("setSolveFor", ["/physics/emw", False]), ("setSolveFor", ["/physics/ht", True])]


# -- values and selections -----------------------------------------------------------------------

@pytest.mark.parametrize("value", [
    "1[mm]", "", "it's", "\\small m", "x|y,'z'", ["1", "2"], [["1", "2"], ["3", ""]],
    ["withsol('sol1',Er)", "withsol('sol1',Ez)"]])
def test_a_value_comes_back(value):
    assert mph._plain(mph._matrix(matrix(value))) == value


def test_a_list_that_is_not_set_is_empty():
    assert mph._plain(mph._matrix("2|-1|2,'0','1'")) == [[], ["0", "1"]]


@pytest.mark.parametrize("text", [
    "", "x", "1", "-1", "1|-2", "2|1,'a'", "1|2,'a'", "1|1,'a'|1,'b'", "1|1,'a", "1|1,'a'b"])
def test_a_value_in_another_form_is_an_error(text):
    with pytest.raises(MphError, match="the value"):
        mph._matrix(text)


def test_selections():
    def read(flags="0", more=(), **explicit):
        e = Element("selection", selType="GEOMDIM", flags=flags)
        SubElement(e, "explicit", explicit)
        for name, words in more:
            SubElement(e, name).text = words
        return mph._chosen(e)

    assert read(dim="2", entities="3,7,1,4") == Chosen([7, 1, 4], dimension=2)
    assert read(dim="2", entities="-3,0,7,1") == Chosen([7, 1], dimension=2)
    assert read(dim="3", entities="2,0,1") == Chosen([1], dimension=3, voids=True)
    assert read("16", dim="3") == Chosen(every=True, dimension=3)
    assert read("256", dim="3") == Chosen(dimension=3, voids=True)
    assert read("272", dim="3") == Chosen(every=True, dimension=3, voids=True)
    assert not read(dim="3")
    assert read("16", [("named", "/selection/sel1")], dim="3") == Chosen(named="sel1")
    with pytest.raises(MphError, match="the selection 'some'"):
        read(dim="3", entities="some")


# -- what is refused -----------------------------------------------------------------------------

def test_a_file_that_is_not_read_says_why(tmp_path):
    path, root = tmp_path / "model.mph", "<Model><ModelNodeList/></Model>"
    assert mph.grow(saved(path, root))[1] == 0
    for made, words in (
            (None, "saved by COMSOL 6.4.0.390, does not hold its model in the form that is known"),
            ("<Other/>", "does not hold its model in the form"),
            ("<Model><ModelNodeList/>", "cannot be read"),
            ('<!DOCTYPE Model><Model><ModelNodeList/></Model>', "a document type or entities"),
            ('<!DOCTYPE Model [<!ENTITY a "aaaa">]><Model><ModelNodeList/>&a;</Model>', "a document type"),
            ("<Model><ModelNodeList/>" + "<a>" * 300 + "</a>" * 300 + "</Model>", "more elements, or deeper"),
            ("<Model><ModelNodeList/>" + " " * 3_000_000 + "</Model>", "beyond what is read")):
        with pytest.raises(MphError, match=words):
            mph.grow(saved(path, made))
    with pytest.raises(MphError, match="protected by a password"):
        mph.grow(saved(path, root, about='<modelInfo passwordProtection="open"/>'))
    for data in (b"", b"no archive", saved(path, root).read_bytes()[:150]):
        path.write_bytes(data)
        with pytest.raises(MphError, match="not a whole .mph file"):
            mph.grow(path)


def test_an_archive_that_is_encrypted_or_lies_about_a_size(tmp_path):
    path = saved(tmp_path / "model.mph", "<Model><ModelNodeList/></Model>")
    whole = path.read_bytes()
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("dmodel.xml")
    place = whole.index(b"PK\x01\x02", whole.index(b"PK\x01\x02") + 4)     # its entry in the list of members
    assert whole[place + 46:][:10] == b"dmodel.xml"
    for at, value, words in ((8, struct.pack("<H", info.flag_bits | 1), "is encrypted"),
                             (24, struct.pack("<I", 2**30), "beyond what is read"),
                             (24, struct.pack("<I", info.file_size + 1), "that the archive gives|whole")):
        path.write_bytes(whole[:place + at] + value + whole[place + at + len(value):])
        with pytest.raises(MphError, match=words):
            mph.grow(path)


def test_the_files_beside_it(tmp_path):
    """The names that the model itself has tell what a file is to it."""
    root = Element("Model")
    SubElement(root, "GeomFeature", tag="imp1")
    path = saved(tmp_path / "model.mph", root)
    for name in ("imp1.step", "all.step"):
        (tmp_path / name).write_text("")
    assert files.sort_out([path]) == (path, {})
    assert files.sort_out([path, tmp_path / "imp1.step"])[1] == {"imp1": str(tmp_path / "imp1.step")}
    assert files.sort_out([tmp_path / "all.step", path])[1] == {"geometry": str(tmp_path / "all.step")}
