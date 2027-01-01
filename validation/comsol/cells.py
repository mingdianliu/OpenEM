# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""One cell of a structure that repeats, under a plane wave: a screen, an absorber, a surface that bends
light, the boundary of glass. ``angle`` is that of the wave from the normal in degrees and ``pol`` its
polarization, "s" across the plane of incidence and "p" in it. ``validation.comsol`` tells what the
models share."""

from __future__ import annotations

import pathlib
import time

import numpy as np

from validation.comsol.shapes import box, lofted, sheet

#: What the pages report: in their text or read off their plots.
PUBLISHED = {
    "frequency_selective_surface_csrr": {"resonance_hz": 4.6e9, "resonance_by_eigenmode_hz": 4.59e9},
    "fresnel_equations": {"reflected": "the Fresnel equations"},
    "brewster_interface": {"reflected_s": 0.148, "reflected_p": 0.0},
    "pyramidal_absorber": {"s11_below_db_up_to_40_deg": -40.0},
    "metasurface_beam_deflector": {"passed_first_order": 0.85, "passed": 0.88, "reflected": 0.12},
    "graphene_metamaterial_perfect_absorber": {"values": {
        "largest at 0 eV": 0.183, "largest at 0.1 eV": 0.456,
        "largest at 0.2 eV": 0.768, "largest at 0.5 eV": 1.0,
        "THz at 0 eV": 2.05, "THz at 0.1 eV": 1.85, "THz at 0.2 eV": 2.05, "THz at 0.5 eV": 2.85}},
}
#: The options of the runs of a model beside ``fine``; models that are not listed have one run.
SWEEP = {
    "fresnel_equations": [{"angle": a, "pol": p} for p in "sp" for a in (0, 20, 40, 56, 70, 80)],
    "brewster_interface": [{"pol": p} for p in "sp"],
    "pyramidal_absorber": [{"angle": a} for a in (0, 10, 20, 30, 40, 50, 60, 70, 80)],
}


def cell(name, wide, z, objects, band, points, *, angle=0.0, pol="s", source, back, on=None, direction="-",
         materials=None, unit=("mm", "GHz"), cells=20.0, **mesh) -> dict:
    """A cell of ``wide`` = (along x, along y) between the heights ``z``, under a wave from the height
    ``source`` that is tilted towards x. ``back`` and ``on`` are the heights at which the orders are
    taken that return and that go on."""
    (low, high), other = z, {"+": "-", "-": "+"}[direction]
    monitors = [{"name": n, "type": "diffraction", "axis": "z", "position": at, "direction": d}
                for n, at, d in (("back", back, other), ("on", on, direction)) if at is not None]
    return {"title": name, "unit": unit[0],
            "frequency": {"min": band[0], "max": band[1], "unit": unit[1], "points": points},
            "materials": materials or {}, "objects": objects,
            "sources": [{"type": "plane_wave", "axis": "z", "direction": direction, "position": source,
                         "angle": angle, "towards": "x", "polarization": {"s": "y", "p": "x"}[pol]}],
            "monitors": monitors,
            "domain": {"center": [0, 0, (low + high) / 2], "size": [*wide, high - low]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
            "mesh": {"cells_per_wavelength": cells, **mesh}}


def frequency_selective_surface_csrr(fine: float = 1.0, angle: float = 0.0, pol: str = "p") -> dict:
    """"Frequency Selective Surface, Periodic Complementary Split Ring Resonator": a ring slot with a
    bridge, in a metal sheet on 2 mm of PTFE."""
    outer, inner, half = 5.0, 3.5, 0.5
    ends = [np.arcsin(half / r) for r in (outer, inner)]
    arcs = [np.linspace(e, 2 * np.pi - e, 180) for e in ends]
    slot = [(outer * np.cos(t), outer * np.sin(t)) for t in arcs[0]]
    slot += [(inner * np.cos(t), inner * np.sin(t)) for t in arcs[1][::-1]]
    square = [(-7.5, -7.5), (7.5, -7.5), (7.5, 7.5), (-7.5, 7.5)]
    return cell(
        "frequency_selective_surface_csrr", (15, 15), (-32, 32),
        [box("substrate", (-7.5, 7.5), (-7.5, 7.5), (-2, 0), "ptfe"), sheet("screen", square, 0, [slot])],
        (3.8, 5.4), 161, angle=angle, pol=pol, source=20, back=26, on=-26,
        materials={"ptfe": {"permittivity": 2.1}},
        max_step={"screen": [0.3 / fine, 0.3 / fine, 0.3 / fine]})


def fresnel_equations(fine: float = 1.0, angle: float = 0.0, pol: str = "s") -> dict:
    """"Fresnel Equations": the flat boundary of glass with an index of 1.5, at a wavelength of 1 m."""
    f = 0.299792458
    return cell(
        "fresnel_equations", (200, 200), (-700, 1100),
        [box("glass", (-100, 100), (-100, 100), (-5000, 0), "glass")],
        (0.995 * f, 1.005 * f), 3, angle=angle, pol=pol, source=700, back=900, on=-500,
        materials={"glass": {"permittivity": 2.25}}, cells=40 * fine)


def brewster_interface(fine: float = 1.0, pol: str = "s") -> dict:
    """"Brewster Interface": the same boundary at the angle at which nothing of the "p" wave returns."""
    return {**fresnel_equations(fine, float(np.degrees(np.arctan(1.5))), pol), "title": "brewster_interface"}


def pyramidal_absorber(fine: float = 1.0, angle: float = 0.0) -> dict:
    """"Modeling of Pyramidal Absorbers for an Anechoic Chamber": pyramids of 50 mm x 50 mm x 120 mm on a
    floor of 25 mm, all of a material that conducts."""
    def square(half, z):
        return [(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)]

    return cell(
        "pyramidal_absorber", (50, 50), (-140, 150),
        [box("floor", (-25, 25), (-25, 25), (-90, -65), "foam"),
         lofted("pyramid", [square(25, -65), square(1e-3, 55)], "foam")],
        (4.97, 5.03), 3, angle=angle, source=90, back=120, on=-120,
        materials={"foam": {"permittivity": 1.0, "conductivity": 0.5}},
        max_step={"pyramid": [2.5 / fine] * 3, "floor": [2.5 / fine] * 3})


def metasurface_beam_deflector(fine: float = 1.0) -> dict:
    """"Metasurface Beam Deflector": six posts of silicon on glass, 500 nm apart, under a wave from the
    glass with the electric field along y."""
    radii, c = (90, 130, 150, 165, 180, 195), 299.792458
    posts = [{"name": f"post{i}", "shape": "cylinder", "axis": "z", "radius": r, "length": 1000,
              "center": [500 * i - 1250, 0, 500], "material": "silicon"} for i, r in enumerate(radii)]
    return cell(
        "metasurface_beam_deflector", (3000, 500), (-1500, 2500),
        [box("glass", (-1500, 1500), (-250, 250), (-9000, 0), "glass"), *posts],
        (0.99 * c / 1.55, 1.01 * c / 1.55), 3, source=-900, back=-1200, on=2000, direction="+",
        materials={"glass": {"permittivity": 1.444 ** 2}, "silicon": {"permittivity": SILICON ** 2}},
        unit=("nm", "THz"), cells=20 * fine)


def graphene_metamaterial_perfect_absorber(out, fine: float = 1.0) -> dict:
    """"Graphene Metamaterial Perfect Absorber": a net of two layers of graphene, squares of 12 um joined by
    bridges of 2 um every 15 um, in a polymer with an index of 1.53, 17.6 um above metal. The largest share of
    the power it takes at four Fermi energies, and where."""
    from openem import em
    from openem.nb import backend
    from validation import run as cases

    backend.WORK_DIR = pathlib.Path(out) / "work"
    pitch, height, low, f = 15.0, 17.6, 0.5 / fine, np.linspace(0.5e12, 5e12, 91)
    rate = 0.5 * 6.582119569e-16 / 1e-13                 # eV, half of hbar over a relaxation time of 0.1 ps
    values, curves, started = {}, {"freq": f}, time.time()
    for fermi in (0.0, 0.1, 0.2, 0.5):
        sheet = em.Graphene(mu_c=fermi, temp=300, gamma=rate, scaling=2).medium
        net = [em.Structure(geometry=em.Box(center=(0, 0, height), size=(a, b, 0)), medium=sheet)
               for a, b in ((12, 12), (em.inf, 2), (2, em.inf))]
        sim = em.Simulation(
            center=(0, 0, 25), size=(pitch, pitch, 50), structures=net,
            medium=em.Medium(permittivity=1.53 ** 2),
            grid_spec=em.GridSpec.uniform(dl=low), run_time=4e-11,
            sources=[em.PlaneWave(center=(0, 0, 32), size=(em.inf, em.inf, 0), direction="-",
                                  source_time=em.GaussianPulse(freq0=2.5e12, fwidth=1.2e12))],
            monitors=[em.FluxMonitor(name="back", center=(0, 0, 42), size=(em.inf, em.inf, 0), freqs=f)],
            boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(),
                                          z=em.Boundary(minus=em.PECBoundary(), plus=em.PML())))
        taken = 1 - np.abs(backend.run(sim, task_name=f"fermi{fermi:g}", verbose=False)["back"].flux.values)
        values[f"largest at {fermi:g} eV"] = float(taken.max())
        values[f"THz at {fermi:g} eV"] = float(f[taken.argmax()] / 1e12)
        curves[f"taken_{fermi:g}"] = taken
    return cases._save(out, {
        "case": "commercial", "which": "graphene_metamaterial_perfect_absorber",
        "options": {"which": "graphene_metamaterial_perfect_absorber", "fine": fine},
        "cells": int(np.prod(sim.grid.num_cells)), "seconds": round(time.time() - started, 2),
        "values": values, "exact": {}}, **curves)


SILICON = 3.48                          # the index of the page's silicon at 1.55 um

MODELS = (
    frequency_selective_surface_csrr,
    fresnel_equations,
    brewster_interface,
    pyramidal_absorber,
    metasurface_beam_deflector)
MEASURES = (graphene_metamaterial_perfect_absorber,)
