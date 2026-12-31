# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The media of ``em.material_library`` against known values and against Tidy3D's library."""

from __future__ import annotations

import numpy as np
import pytest

from openem import em

ENTRIES = [(key, variant) for key, item in em.material_library.items() if hasattr(item, "variants")
           for variant in item.variants]


def _index(key, wavelength):
    return np.sqrt(complex(em.material_library[key].medium.eps_model(em.C_0 / wavelength)))


@pytest.mark.parametrize("key, wavelength, n", [
    ("FusedSilica", 1.55, 1.4440), ("BK7", 0.5876, 1.5168), ("cSi", 1.55, 3.4777),
    ("Si3N4", 1.55, 1.9963), ("GaAs", 1.55, 3.3702), ("Ge", 4.0, 4.0244), ("InP", 1.55, 3.1649)])
def test_the_index_of_a_glass_or_crystal(key, wavelength, n):
    assert _index(key, wavelength) == pytest.approx(n, abs=2e-3)


def test_the_metals_reflect_and_absorb():
    for key in ("Ag", "Al", "Au", "Cu"):
        eps = complex(em.material_library[key].medium.eps_model(em.C_0 / 1.55))
        assert eps.real < -50 and eps.imag > 1


def test_what_an_entry_says():
    silver = em.material_library["Ag"]
    assert silver.medium is silver["RakicLorentzDrude1998"]
    assert "Rakic" in silver.variants[silver.default].reference
    with pytest.raises(KeyError, match="no variant 'other'"):
        silver["other"]
    crystal = em.material_library["LiNbO3"].medium(optical_axis=1)
    n = [np.sqrt(e.real) for e in crystal.eps_diagonal(em.C_0 / 1.55)]
    assert n == pytest.approx([2.2111, 2.1376, 2.2111], abs=1e-3)
    with pytest.raises(ValueError, match="optical_axis"):
        em.material_library["LiNbO3"].medium(optical_axis=3)


@pytest.mark.parametrize("key, variant", ENTRIES)
def test_the_same_as_the_entry_of_tidy3d(key, variant):
    """Over the band of the measurements. Their silicon is a fit of one pole to the formula."""
    td = pytest.importorskip("tidy3d")
    ours, theirs = (lib[key][variant] for lib in (em.material_library, td.material_library))
    if key == "LiNbO3":
        ours, theirs = ours(optical_axis=2), theirs(optical_axis=2)
        lo, hi = ours.xx.frequency_range
    else:
        assert np.allclose(ours.frequency_range, theirs.frequency_range, rtol=2e-3)
        lo, hi = ours.frequency_range
    for f in np.geomspace(1.001 * lo, 0.999 * hi, 23):
        a, b = (np.sqrt(np.asarray(m.eps_diagonal(f), complex)) for m in (ours, theirs))
        assert np.abs(a - b).max() < (1e-4 if key == "cSi" else 1e-8) * np.abs(b).max(), (f, a, b)
