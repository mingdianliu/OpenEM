# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The scene of a simulation made with :mod:`openem.em` is that of the same one made with Tidy3D's
classes: every array the solver takes, for each kind of source, medium, monitor and boundary."""

import dataclasses

import numpy as np
import pytest

import openem.em as em
from openem import scene

td = pytest.importorskip("tidy3d")

F0 = 2.0e14


def _pulse(lib):
    return lib.GaussianPulse(freq0=F0, fwidth=2.5e13)


def _simulation(lib, **fields):
    """A small domain with a silicon block in it."""
    block = lib.Structure(geometry=lib.Box(center=(0.05, 0.02, 0.1), size=(0.42, 0.5, 0.33)),
                          medium=lib.Medium(permittivity=12.1))
    return lib.Simulation(**{**dict(
        size=(1.6, 1.5, 1.8), run_time=8e-14, grid_spec=lib.GridSpec.uniform(dl=0.05),
        structures=[block], boundary_spec=lib.BoundarySpec.all_sides(lib.PML()),
        sources=[lib.PointDipole(center=(-0.4, 0.013, -0.3), polarization="Ey", source_time=_pulse(lib))],
        monitors=[lib.FieldMonitor(center=(0, 0, 0), size=(lib.inf, 0, lib.inf), freqs=[F0], name="cut")],
    ), **fields})


def _periodic(lib):
    side = lib.Boundary.periodic()
    return lib.BoundarySpec(x=side, y=side, z=lib.Boundary.pml())


def _bloch(lib, source):
    return lib.BoundarySpec(
        x=lib.Boundary.bloch_from_source(source=source, domain_size=1.6, axis=0),
        y=lib.Boundary.bloch_from_source(source=source, domain_size=1.5, axis=1),
        z=lib.Boundary.pml())


def plane_wave(lib):
    return _simulation(lib, boundary_spec=_periodic(lib), sources=[lib.PlaneWave(
        center=(0, 0, -0.6), size=(lib.inf, lib.inf, 0), direction="+", pol_angle=np.pi / 2,
        source_time=_pulse(lib))])


def slanted_wave(lib):
    source = lib.PlaneWave(center=(0, 0, -0.6), size=(lib.inf, lib.inf, 0), direction="+",
                           angle_theta=0.3, angle_phi=0.7, pol_angle=0.4, source_time=_pulse(lib))
    return _simulation(lib, boundary_spec=_bloch(lib, source), sources=[source])


def beam(lib):
    return _simulation(lib, sources=[lib.GaussianBeam(
        center=(0.02, 0.01, 0.6), size=(1.2, 1.2, 0), direction="-", waist_radius=0.5,
        waist_distance=0.7, pol_angle=0.3, source_time=_pulse(lib))])


def slanted_beam(lib):
    source = lib.GaussianBeam(center=(0.02, 0.01, -0.6), size=(1.2, 1.2, 0), direction="+",
                              waist_radius=0.6, angle_theta=0.2, angle_phi=0.5, pol_angle=1.1,
                              source_time=_pulse(lib))
    return _simulation(lib, boundary_spec=_bloch(lib, source), sources=[source])


def elliptic_beam(lib):
    return _simulation(lib, sources=[lib.AstigmaticGaussianBeam(
        center=(0, 0, -0.6), size=(1.2, 1.2, 0), direction="+", waist_sizes=(0.4, 0.7),
        waist_distances=(-0.3, 0.2), pol_angle=0.3, source_time=_pulse(lib))])


def total_field_box(lib):
    return _simulation(lib, sources=[lib.TFSF(
        center=(0, 0, 0), size=(1.0, 1.0, 1.0), injection_axis=2, direction="+", pol_angle=0.3,
        source_time=_pulse(lib))])


def slanted_box(lib):
    return _simulation(lib, sources=[lib.TFSF(
        center=(0, 0, 0), size=(1.0, 1.0, 1.0), injection_axis=2, direction="-", pol_angle=0.3,
        angle_theta=0.35, angle_phi=0.6, source_time=_pulse(lib))])


def current_sheet(lib):
    x, y = np.linspace(-0.3, 0.3, 7), np.linspace(-0.2, 0.2, 5)
    values = np.exp(-(x[:, None] ** 2 + y[None, :] ** 2) / 0.05) * np.exp(1j * x[:, None])
    data = lib.ScalarFieldDataArray(values[:, :, None, None],
                                    coords=dict(x=x, y=y, z=[0.0], f=[F0]))
    return _simulation(lib, sources=[lib.CustomCurrentSource(
        center=(0, 0, -0.5), size=(0.6, 0.4, 0), source_time=_pulse(lib),
        current_dataset=lib.FieldDataset(Ex=data, Hy=data))])


def pixels(lib):
    rng = np.random.default_rng(3)
    x, y = np.linspace(-0.4, 0.4, 9), np.linspace(-0.3, 0.3, 7)
    eps = lib.SpatialDataArray(1.0 + 5.0 * rng.random((9, 7, 1)), coords=dict(x=x, y=y, z=[0.0]))
    return _simulation(lib, subpixel=False, structures=[lib.Structure(
        geometry=lib.Box(size=(0.8, 0.6, 0.3)),
        medium=lib.CustomMedium(permittivity=eps, interp_method="linear"))])


def dispersive(lib):
    boxes = [lib.Box(center=(x, 0, 0), size=(0.25, 0.5, 0.3)) for x in (-0.45, -0.15, 0.15, 0.45)]
    media = [lib.Lorentz(eps_inf=2.0, coeffs=[(1.2, 4e14, 1e13)]),
             lib.Drude(eps_inf=5.0, coeffs=[(2.1e15, 2.5e13)]),
             lib.Debye(eps_inf=2.0, coeffs=[(1.5, 1e-15)]),
             lib.Sellmeier(coeffs=[(1.0, 0.0071), (0.4, 0.02)])]
    return _simulation(lib, structures=[lib.Structure(geometry=g, medium=m)
                                        for g, m in zip(boxes, media)])


def poles(lib):
    medium = lib.PoleResidue(eps_inf=2.5, poles=[(-1e14 + 2e15j, 3e14 - 6e15j), (-3e13 + 0j, 4e14 + 0j)])
    return _simulation(lib, structures=[lib.Structure(geometry=lib.Sphere(radius=0.35), medium=medium)])


def shapes(lib):
    slab = lib.PolySlab(vertices=[(-0.5, -0.4), (0.1, -0.5), (0.3, 0.3), (-0.2, 0.2)], axis=2,
                        slab_bounds=(-0.31, 0.07), sidewall_angle=0.1)
    ring = lib.ClipOperation(operation="difference",
                             geometry_a=lib.Cylinder(radius=0.4, length=0.3, axis=2),
                             geometry_b=lib.Cylinder(radius=0.2, length=0.4, axis=2))
    return _simulation(lib, structures=[
        lib.Structure(geometry=slab, medium=lib.Medium(permittivity=2.0)), lib.Structure(geometry=ring, medium=lib.Medium(permittivity=3)),
        lib.Structure(geometry=lib.Box(center=(0, 0, -0.6), size=(0.6, 0.6, 0)), medium=lib.PECMedium())])


CASES = [plane_wave, slanted_wave, beam, slanted_beam, elliptic_beam, total_field_box, slanted_box,
         current_sheet, pixels, dispersive, poles, shapes]


def _arrays(value, path="scene"):
    """Every number of a scene, by its path."""
    if type(value).__module__.startswith("openem.em"):         # an object of the simulation
        return
    if dataclasses.is_dataclass(value):
        for f in dataclasses.fields(value):
            yield from _arrays(getattr(value, f.name), f"{path}.{f.name}")
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _arrays(v, f"{path}[{k!r}]")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from _arrays(v, f"{path}[{i}]")
    elif isinstance(value, (np.ndarray, int, float, complex, np.generic)):
        yield path, np.asarray(value)


@pytest.mark.parametrize("make", CASES, ids=lambda f: f.__name__)
def test_both_libraries_give_the_same_scene(make, monkeypatch):
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    ours, theirs = (dict(_arrays(scene.from_simulation(make(lib)))) for lib in (em, td))
    assert ours.keys() == theirs.keys()
    apart = {}
    for path, a in ours.items():
        b = theirs[path]
        assert a.shape == b.shape, path
        if not np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
            most = np.nanmax(np.abs(b.astype(complex)))
            apart[path] = float(np.nanmax(np.abs(a.astype(complex) - b)) / max(most, 1e-300))
    far = {path: v for path, v in apart.items() if v > 1e-9}
    # a component that is zero but for rounding has no scale of its own
    for path in list(far):
        group = [np.nanmax(np.abs(b.astype(complex))) for q, b in theirs.items()
                 if q.rsplit(".", 1)[0] == path.rsplit(".", 1)[0] and b.shape == theirs[path].shape
                 and q.rsplit(".", 1)[-1][:1] == path.rsplit(".", 1)[-1][:1]]
        if np.nanmax(np.abs(ours[path] - theirs[path])) <= 1e-12 * max(group):
            del far[path]
    assert not far, far
