# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The structures from the public pages of COMSOL Multiphysics and Ansys HFSS: what is listed can be run."""

import pytest

from openem import spec
from validation import commercial, comsol, hfss


def test_every_structure_has_one_name_and_one_page():
    ours = set(comsol.MODELS) | set(comsol.MEASURES)
    assert not ours & set(hfss.DESCRIPTIONS)
    assert not set(commercial.MODELS) & set(commercial.MEASURES)
    assert set(comsol.PUBLISHED) <= ours
    assert set(hfss.DESCRIPTIONS) == set(hfss.MODELS) | set(hfss.MEASURES)
    assert all(comsol.page(name).startswith("https://doc.comsol.com/") for name in ours)
    assert {hfss.page(name).split("/")[2] for name in hfss.DESCRIPTIONS} == {
        "ansyshelp.ansys.com", "examples.aedt.docs.pyansys.com"}


def test_every_run_is_of_a_structure():
    names = set(commercial.MODELS) | set(commercial.MEASURES)
    assert set(commercial.COARSER) <= names and set(commercial.SWEEP) <= names
    assert {options["which"] for _, _, options in commercial.PLAN} == names


@pytest.mark.parametrize("name", [*comsol.MODELS, *hfss.DESCRIPTIONS])
def test_a_description_is_accepted(name):
    make = {**comsol.MODELS, **hfss.DESCRIPTIONS}[name]
    for options in commercial.SWEEP.get(name, ({},)):
        spec.normalize(make(**options))
