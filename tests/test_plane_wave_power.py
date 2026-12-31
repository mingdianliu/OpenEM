# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The power of a plane wave through a part of its cross-section.

A plane wave carries unit power through the whole cross-section of the simulation. A flux monitor that
covers a part of it reads the power through that part, and what it reads is the flux of the fields of
the same run, which are normalized by the same source."""

from __future__ import annotations

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

import openem
from openem import normalize
from openem import scene as scene_mod

F0, DL, L = 3.0e14, 0.05, 1.0


def _sim(size=(L, L, 2.0), structures=()) -> "td.Simulation":
    plane = (td.inf, td.inf, 0)
    quarters = [(0.25 * L * a, 0.25 * L * b) for a in (1, -1) for b in (1, -1)]
    monitors = [td.FluxMonitor(center=(0, 0, 0.3), size=plane, freqs=[F0], name="whole")]
    monitors += [td.FluxMonitor(center=(*c, 0.3), size=(0.5 * L, 0.5 * L, 0), freqs=[F0], name=f"q{i}")
                 for i, c in enumerate(quarters)]
    some = dict(center=(0.25 * L, 0, 0.3), size=(0.3 * L, 0.4 * L, 0), freqs=[F0])
    monitors += [td.FluxMonitor(**some, name="some"), td.FieldMonitor(**some, name="fields")]
    return td.Simulation(
        size=size, grid_spec=td.GridSpec.uniform(dl=DL), structures=list(structures), monitors=monitors,
        sources=[td.PlaneWave(center=(0, 0, -0.5), size=plane, direction="+",
                              source_time=td.GaussianPulse(freq0=F0, fwidth=0.1 * F0))],
        run_time=2e-13, boundary_spec=td.BoundarySpec(x=td.Boundary.periodic(), y=td.Boundary.periodic(),
                                                      z=td.Boundary.pml()))


def test_fields_and_flux_are_divided_by_the_same_source():
    sc = scene_mod.from_simulation(_sim())
    of_flux, of_fields = normalize.plane_flux_divisor(sc, [F0]), normalize.flux_norm(sc, [F0])
    np.testing.assert_allclose(of_flux, of_fields, rtol=1e-6)
    assert normalize.source_area(sc) == pytest.approx(L * L * 1e-12)


def test_a_part_of_the_plane_reads_its_part_of_the_power(monkeypatch, tmp_path):
    """In vacuum a quarter of the plane carries a quarter of the power. Behind a block that covers a
    part of the cell the parts differ; they still add up to the whole, and a small monitor reads the
    flux of the fields recorded on the same rectangle."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    block = td.Structure(geometry=td.Box(center=(0.2, 0.1, 0), size=(0.4, 0.5, 0.3)),
                         medium=td.Medium(permittivity=6.0))
    for structures in ((), (block,)):
        data = openem.run(_sim(structures=structures))
        flux = {m.name: float(data[m.name].flux.values[0]) for m in data.simulation.monitors
                if m.type == "FluxMonitor"}
        parts = [flux[f"q{i}"] for i in range(4)]
        assert sum(parts) == pytest.approx(flux["whole"], rel=1e-3)
        assert flux["some"] == pytest.approx(float(data["fields"].flux.values[0]), rel=0.02)
        if structures:
            assert max(parts) > 1.1 * min(parts) and flux["whole"] < 0.99
        else:
            np.testing.assert_allclose(parts, 0.25, rtol=0.01)
            assert flux["some"] == pytest.approx(0.12, rel=0.01)
