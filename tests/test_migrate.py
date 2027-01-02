# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Reading the files of other programs: expressions with units, the calls of a Java file, and the tree they
build.

The files are text written here. Nothing in them is ever run."""

from __future__ import annotations

import math

import pytest

from openem.migrate.expressions import ExpressionError, Names
from openem.migrate.java import JavaError, calls
from openem.migrate.tree import TreeError, grow


def wrap(*lines) -> str:
    """A class as COMSOL saves it: a method that builds the model, and a ``main`` that calls it."""
    return ("import com.comsol.model.*;\n/** A model. */\npublic class m {\n  public static Model run() {\n"
            "    Model model = ModelUtil.create(\"Model\");\n" + "\n".join(f"    {line}" for line in lines)
            + "\n    return model;\n  }\n  public static void main(String[] args) {\n    run();\n  }\n}\n")


# -- expressions ----------------------------------------------------------------------------------

@pytest.mark.parametrize("text, unit, number", [
    ("3[mm]", "m", 3e-3),
    ("1 + 2*3^2", "1", 19.0),
    ("-2^2", "1", -4.0),
    ("2^-1", "1", 0.5),
    ("(2^3)^2", "1", 64.0),
    ("(1+2)/4", "1", 0.75),
    ("1[mil]", "um", 25.4),
    ("2[\u00b5m]", "nm", 2000.0),
    ("10[GHz]", "MHz", 1e4),
    ("c_const/10[GHz]", "mm", 29.9792458),
    ("sin(30[deg])", "1", 0.5),
    ("atan2(1,1)", "1", math.pi / 4),
    ("sqrt(4[mm^2])", "mm", 2.0),
    ("max(1[mm], 2[mil])", "mm", 1.0),
    ("if(2>1, 5, 7)", "1", 5.0),
    ("5.8e7[S/m]", "S/m", 5.8e7),
    ("1/(1[ohm]*1[m])", "S/m", 1.0),
])
def test_the_value_of_an_expression(text, unit, number):
    assert Names()(text).to(unit) == pytest.approx(number, rel=1e-12)


def test_a_unit_next_to_its_number():
    assert Names(attached=True)("2*3mm").to("mm") == pytest.approx(6.0)
    with pytest.raises(ExpressionError):
        Names()("3mm")


def test_parameters_refer_to_each_other_in_any_order():
    names = Names({"b": "2*a", "a": "w/3", "w": "6[mm]"})
    assert names("a + b").to("mm") == pytest.approx(6.0)


def test_a_plain_number_takes_the_unit_of_its_place():
    assert Names()("3").to("mm") == 3.0
    assert Names().within("mm")("3").to("mm") == 3.0


def test_a_list_and_a_range():
    values = Names({"f0": "1[GHz]"}).list("f0 range(2[GHz],1[GHz],4[GHz])")
    assert [v.to("GHz") for v in values] == pytest.approx([1, 2, 3, 4])


@pytest.mark.parametrize("text, values", [
    ("range(0,1,2)*a", [0, 3, 6]), ("a + range(0[mm],2[mm],(1+1)*2[mm])/2", [3, 4, 5]),
    ("range(1,2)[um]", [1e-3, 2e-3]),
    ("range(1,1,2)*a range(1[mm],1[mm],1[mm])", [3, 6, 1])])
def test_a_range_within_an_expression(text, values):
    assert [v.to("mm") for v in Names({"a": "3[mm]"}).list(text)] == pytest.approx(values)


@pytest.mark.parametrize("text, word", [
    ("1 +", "end"),
    ("nothing*2", "nothing"),
    ("1[mm] + 1[GHz]", "dimension"),
    ("2[apples]", "apples"),
    ("__import__('os')", "__import__"),
    ("open(1)", "open"),
    ("(1", ")"),
    ("2^3^2", "brackets"),                                   # which comes first is a matter of convention
])
def test_what_is_not_an_expression_is_an_error_that_names_it(text, word):
    with pytest.raises(ExpressionError) as e:
        Names()(text).to("1")
    assert word in str(e.value)


def test_parameters_that_go_in_a_circle():
    with pytest.raises(ExpressionError):
        Names({"a": "b", "b": "a+1"})("a")


def test_a_length_is_not_a_frequency():
    with pytest.raises(ExpressionError):
        Names()("3[mm]").to("GHz")


# -- the calls of a file --------------------------------------------------------------------------

def test_the_calls_come_with_plain_values():
    out = calls(wrap('model.param().set("w", "3[mm]", "the \\"width\\"");',
                     'model.component("comp1").geom("geom1").feature("b").set("size",',
                     '        new String[]{"w", "1e-3"});',
                     'model.a("x").set(new double[][]{{1, -2.5}, {3, 4}}, true, null);'))
    assert [chain for _, chain in out] == [
        [("param", []), ("set", ["w", "3[mm]", 'the "width"'])],
        [("component", ["comp1"]), ("geom", ["geom1"]), ("feature", ["b"]), ("set", ["size", ["w", "1e-3"]])],
        [("a", ["x"]), ("set", [[[1, -2.5], [3, 4]], True, None])]]


def test_methods_come_in_the_order_in_which_main_calls_them():
    text = (
        'public class m {\n  public static Model run() {\n    Model model = ModelUtil.create("M");\n'
        "    model.a();\n    return model;\n  }\n  public static Model run2(Model model) {\n    model.b();\n"
        "    return model;\n  }\n  public static void main(String[] args) {\n    Model model = run();\n"
        "    run2(model);\n  }\n}\n"
    )
    assert [chain[0][0] for _, chain in calls(text)] == ["a", "b"]


@pytest.mark.parametrize("line", ['if (true) { model.a(); }', 'int n = 3;', 'for (;;) {}'])
def test_a_statement_of_another_form_is_an_error(line):
    with pytest.raises(JavaError) as e:
        calls(wrap(line))
    assert "line" in str(e.value)


# -- the tree -------------------------------------------------------------------------------------

GEOMETRY = (
    'model.component().create("comp1", true);',
    'model.component("comp1").geom().create("geom1", 3);',
    'model.component("comp1").geom("geom1").create("blk1", "Block");',
    'model.component("comp1").geom("geom1").feature("blk1").set("size", new String[]{"1", "2", "3"});',
)
AT = 'model.component("comp1").geom("geom1")'


def tree(*lines, study=1):
    return grow(calls(wrap(*GEOMETRY, *lines)), study)


def feature(model, tag):
    return model.all("component")["comp1"].all("geom")["geom1"].all("feature")[tag]


def test_settings_are_set_changed_and_copied():
    model, _, _ = tree(f'{AT}.feature("blk1").setIndex("size", "5", 1);',
                       f'{AT}.feature().duplicate("blk2", "blk1");',
                       f'{AT}.feature("blk2").set("size", new String[]{{"7", "7", "7"}});',
                       f'{AT}.feature("blk2").label("Second");', f'{AT}.feature("blk2").active(false);')
    assert feature(model, "blk1").get("size") == ["1", "5", "3"]
    second = feature(model, "blk2")
    assert (second.type, second.get("size"), second.name, second.active) == (
        "Block", ["7", "7", "7"], "Second (blk2)", False)


def test_a_removed_feature_is_gone_and_an_unknown_one_an_error():
    model, _, _ = tree(f'{AT}.feature().remove("blk1");')
    assert "blk1" not in model.all("component")["comp1"].all("geom")["geom1"].all("feature")
    with pytest.raises(TreeError) as e:
        tree(f'{AT}.feature("blk9").set("size", "1");')
    assert "blk9" in str(e.value) and "line" in str(e.value)


def test_a_study_ends_where_the_model_is_solved():
    later = (
        'model.sol("sol1").runAll();',
        f'{AT}.feature("blk1").set("size", new String[]{{"9", "9", "9"}});',
        'model.sol("sol1").runAll();',
    )
    first, solved, _ = tree(*later)
    assert solved == 1 and feature(first, "blk1").get("size") == ["1", "2", "3"]
    second, solved, _ = tree(*later, study=2)
    assert solved == 2 and feature(second, "blk1").get("size") == ["9", "9", "9"]


def test_numbers_belong_to_the_geometry_of_their_moment():
    pick = 'model.component("comp1").material("mat1").selection().set(new int[]{1});'
    model, _, geometries = tree('model.component("comp1").material().create("mat1", "Common");', pick)
    chosen = model.all("component")["comp1"].all("material")["mat1"].selections[""]
    assert chosen.items == [1] and chosen.version == len(geometries) - 1
    model, _, geometries = tree('model.component("comp1").material().create("mat1", "Common");', pick,
                                f'{AT}.create("blk2", "Block");')
    chosen = model.all("component")["comp1"].all("material")["mat1"].selections[""]
    assert chosen.version < len(geometries) - 1


def test_the_constants_are_those_of_physics():
    names = Names()
    assert names("Z0_const").to("ohm") == pytest.approx(376.730313, rel=1e-8)
    assert names("1/sqrt(epsilon0_const*mu0_const)").to("m/s") == pytest.approx(299_792_458, rel=1e-9)
    assert names("2*pi").to("1") == pytest.approx(2 * math.pi)


def test_an_imaginary_number():
    names = Names({"n": "3"})
    assert names("-38-10.9j").number == -38 - 10.9j and names("2i*n").number == 6j
    assert names("1e2j[S/m]").number == 100j
    with pytest.raises(ExpressionError):
        names("3n")


@pytest.mark.parametrize("text, why", (
    ("2^100000", "too large"), ("(" * 5000 + "1" + ")" * 5000, "nested too deep"),
    ("-" * 5000 + "1", "nested too deep")))
def test_an_expression_without_end_is_an_error(text, why):
    with pytest.raises(ExpressionError, match=why):
        Names()(text)
    with pytest.raises(ExpressionError, match="more than"):
        Names().list("range(0, 1e-9, 1)")
