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
        lib.Structure(geometry=slab, medium=lib.Medium(permittivity=2.0)),
        lib.Structure(geometry=ring, medium=lib.Medium(permittivity=3)),
        lib.Structure(geometry=lib.Box(center=(0, 0, -0.6), size=(0.6, 0.6, 0)), medium=lib.PECMedium())])


def full_tensor(lib):
    """A turned uniaxial crystal with a loss, and a magneto-optic body over part of it."""
    turned = lib.FullyAnisotropicMedium.from_diagonal(
        xx=lib.Medium(permittivity=2.2, conductivity=0.01),
        yy=lib.Medium(permittivity=2.2, conductivity=0.01),
        zz=lib.Medium(permittivity=4.0), rotation=lib.RotationAroundAxis(axis=(0.3, 1.0, 0.5), angle=0.6))
    magnetic = lib.FullyAnisotropicMedium(permittivity=3 * np.eye(3),
                                          conductivity=[[0, 0.02, 0], [-0.02, 0, 0], [0, 0, 0]])
    return _simulation(lib, structures=[
        lib.Structure(geometry=lib.Box(size=(0.8, 0.6, 0.3)), medium=turned),
        lib.Structure(geometry=lib.Sphere(center=(0.3, 0, 0), radius=0.25), medium=magnetic)])


def _on_a_substrate(lib, medium, **fields):
    """A sheet that lies half on a substrate, a little off the grid line, under a later rod."""
    return _simulation(lib, structures=[
        lib.Structure(geometry=lib.Box(center=(-0.5, 0, -0.45), size=(1.0, 3, 0.9)),
                      medium=lib.Medium(permittivity=2.1)),
        lib.Structure(geometry=lib.Box(center=(0.02, 0, 0.01), size=(0.9, 0.7, 0)), medium=medium),
        lib.Structure(geometry=lib.Box(center=(0.2, 0, 0.1), size=(0.2, 0.2, 0.3)),
                      medium=lib.Medium(permittivity=5))], **fields)


def sheet(lib):
    return _on_a_substrate(lib, lib.Medium2D(
        ss=lib.Medium(permittivity=1.3, conductivity=2e-3),
        tt=lib.PoleResidue(eps_inf=1.1, poles=[(-1e14 + 2e15j, 1e13 - 2e14j), (0, 1e13)])))


def conducting_sheet(lib):
    return _on_a_substrate(lib, lib.PEC2D, subpixel=False)


def upright_sheet(lib):
    """Normal along y, in a layer whose cells differ in size across the sheet."""
    lines = np.concatenate([np.linspace(-0.75, 0.1, 18), np.linspace(0.13, 0.75, 21)])
    return _simulation(lib, grid_spec=lib.GridSpec(
        grid_x=lib.UniformGrid(dl=0.05), grid_y=lib.CustomGridBoundaries(coords=lines),
        grid_z=lib.UniformGrid(dl=0.05)),
        structures=[lib.Structure(geometry=lib.Box(center=(0, 0.4, 0), size=(3, 0.6, 3)),
                                  medium=lib.Medium(permittivity=3)),
                    lib.Structure(geometry=lib.Cylinder(center=(0, 0.1, 0), axis=1, radius=0.4, length=0),
                                  medium=lib.Medium2D(ss=lib.Medium(conductivity=1e-3),
                                                      tt=lib.Medium(conductivity=2e-3)))])


def modulated(lib):
    x, y = np.linspace(-0.4, 0.4, 5), np.linspace(-0.3, 0.3, 4)
    phase = lib.SpatialDataArray((x[:, None] + y[None, :])[:, :, None], coords=dict(x=x, y=y, z=[0.0]))
    spec = lib.ModulationSpec(permittivity=lib.SpaceTimeModulation(
        space_modulation=lib.SpaceModulation(amplitude=0.7, phase=phase, interp_method="linear"),
        time_modulation=lib.ContinuousWaveTimeModulation(freq0=3e12, amplitude=0.4, phase=0.3)))
    return _simulation(lib, structures=[lib.Structure(
        geometry=lib.Box(size=(0.8, 0.6, 0.3)), medium=lib.Medium(permittivity=1.25, modulation_spec=spec))])


def _pattern(lib, kind=float):
    rng = np.random.default_rng(5)
    x, y = np.linspace(-0.4, 0.4, 9), np.linspace(-0.3, 0.3, 7)

    def data(low, high):
        return lib.SpatialDataArray((low + (high - low) * rng.random((9, 7, 1))).astype(kind),
                                    coords=dict(x=x, y=y, z=[0.0]))
    return data


def resonant_pixels(lib):
    data = _pattern(lib)
    medium = lib.CustomLorentz(
        eps_inf=data(2, 2), coeffs=[(data(0, 1.5), data(3e14, 3e14), data(1e13, 1e13))])
    return _simulation(lib, subpixel=False, structures=[
        lib.Structure(geometry=lib.Box(size=(0.8, 0.6, 0.3)), medium=medium)])


def pixels_of_poles(lib):
    data = _pattern(lib, complex)
    a = data(1, 1) * (-2e14 + 1.9e15j)
    medium = lib.CustomPoleResidue(eps_inf=_pattern(lib)(1.5, 1.5), poles=[(a, data(0, 1) * -3e14j)],
                                   interp_method="linear")
    return _simulation(lib, subpixel=False, structures=[
        lib.Structure(geometry=lib.Box(size=(0.8, 0.6, 0.3)), medium=medium)])


def pixels_per_axis(lib):
    data = _pattern(lib)
    medium = lib.CustomAnisotropicMedium(**{
        a: lib.CustomMedium(permittivity=data(1, high)) for a, high in (("xx", 3), ("yy", 5), ("zz", 9))})
    return _simulation(lib, subpixel=False, structures=[
        lib.Structure(geometry=lib.Box(size=(0.8, 0.6, 0.3)), medium=medium)])


def priorities(lib):
    """The order of the list is not the order in which the structures hold."""
    boxes = [lib.Box(center=(x, 0, 0), size=(0.5, 0.5, 0.3)) for x in (-0.3, 0, 0.3)]
    return _simulation(lib, structure_priority_mode="conductor", structures=[
        lib.Structure(geometry=boxes[0], medium=lib.Medium(permittivity=2), priority=3),
        lib.Structure(geometry=boxes[1], medium=lib.Medium(permittivity=4)),
        lib.Structure(geometry=lib.Box(center=(0, 0, 0.3), size=(1, 0.2, 0.2)), medium=lib.PECMedium()),
        lib.Structure(geometry=lib.Box(center=(0.1, 0, 0.3), size=(0.3, 0.3, 0.3)),
                      medium=lib.Medium(permittivity=6)),
        lib.Structure(geometry=boxes[2], medium=lib.Medium(permittivity=8), priority=-2)])


def bent_edges(lib):
    """A slab with an arc that bends out and one that bends in, drawn clockwise."""
    slab = lib.PolySlab(vertices=[(-0.41, 0.31), (0.38, 0.27), (0.39, -0.29), (-0.42, -0.33)], axis=1,
                        slab_bounds=(-0.31, 0.07), bulges=[-0.6, 0, 0.3, 0])
    return _simulation(lib, structures=[lib.Structure(geometry=slab, medium=lib.Medium(permittivity=6))])


def copies(lib):
    turns = [lib.Transformed.rotation(a, 2) for a in (0.2, -0.5)]
    row = lib.GeometryArray(geometry=lib.Box(size=(0.3, 0.2, 0.4)), transforms=turns,
                            offsets=[(-0.3, 0, 0), (0.3, 0.1, 0)])
    ball = lib.Box(center=(0.2, 0.1, 0.2), size=(0.3, 0.2, 0.2)).rotated(0.4, 1).reflected((1, 0, 1))
    return _simulation(lib, structures=[
        lib.Structure(geometry=row, medium=lib.Medium(permittivity=6)),
        lib.Structure(geometry=ball.scaled(1.2, 0.8, 1).translated(0, 0, -0.3),
                      medium=lib.Medium(permittivity=3))])


def open_metal(lib):
    """A metal that the fields enter."""
    return _simulation(lib, subpixel=False, structures=[lib.Structure(
        geometry=lib.Box(size=(0.8, 0.6, 0.3)), medium=lib.LossyMetalMedium(
            conductivity=0.5, frequency_range=(1e14, 3e14), penetrable=True))])


def given_fields(lib):
    """Both tangential fields of a wave on a plane, and one component of E on another."""
    x, z = np.linspace(-0.4, 0.4, 9), np.linspace(-0.3, 0.3, 7)

    def data(size):
        values = size * np.exp(-(x[:, None] ** 2 + z[None, :] ** 2) / 0.05) * np.exp(2j * x[:, None])
        return lib.ScalarFieldDataArray(values[:, None, :, None], coords=dict(x=x, y=[0.0], z=z, f=[F0]))
    return _simulation(lib, sources=[
        lib.CustomFieldSource(center=(0, -0.5, 0), size=(0.8, 0, 0.6), source_time=_pulse(lib),
                              field_dataset=lib.FieldDataset(Ex=data(1), Ez=data(0.3j),
                                  Hx=data(-0.3j / 377), Hz=data(1 / 377))),
        lib.CustomFieldSource(center=(0, 0.5, 0), size=(0.8, 0, 0.6), source_time=_pulse(lib),
                              field_dataset=lib.FieldDataset(Ex=data(1)))])


def _with_pulse(lib, source_time):
    return _simulation(lib, boundary_spec=_periodic(lib), run_time=3e-14, sources=[lib.PlaneWave(
        center=(0, 0, -0.6), size=(lib.inf, lib.inf, 0), direction="+", source_time=source_time)])


def broad_pulse(lib):
    return _with_pulse(lib, lib.BroadbandPulse(freq_range=(1e14, 5e14), minimum_amplitude=0.3))


def sampled_pulse(lib):
    t = np.linspace(0, 2e-14, 101)
    return _with_pulse(lib, lib.CustomSourceTime.from_values(
        freq0=F0, fwidth=5e13, values=np.exp(-((t - 1e-14) / 3e-15) ** 2 + 0.2j), dt=t[1]))


def step(lib):
    """A current that rises and stays."""
    return _simulation(lib, normalize_index=None, sources=[lib.PointDipole(
        center=(-0.4, 0.013, -0.3), polarization="Ey",
        source_time=lib.BasebandStep(rise_time=4e-15, offset=2.5, amplitude=2))])


def far_fields(lib):
    """The faces that projections are worked out from."""
    box = dict(center=(0, 0, 0), size=(1.0, 0.9, 1.1), freqs=[F0])
    angles = dict(theta=[0, 0.5], phi=[0, 1.0])
    return _simulation(lib, monitors=[
        lib.FieldProjectionAngleMonitor(name="a", exclude_surfaces=("z-",), **angles, **box),
        lib.FieldProjectionCartesianMonitor(name="b", x=[0], y=[0], proj_axis=2, proj_distance=5, **box),
        lib.FieldProjectionKSpaceMonitor(name="c", ux=[0], uy=[0], proj_axis=2, center=(0, 0, 0.6),
                                         size=(1, 1, 0), freqs=[F0]),
        lib.DirectivityMonitor(name="d", **angles, **box),
        lib.FieldMonitor(name="f", interval_space=(2, 3, 1), **box)])


def resistors(lib):
    """One between two conducting strips, one on a single cell between two more, and a ring."""
    strips = [lib.Structure(geometry=lib.Box(center=(x, -0.5, 0.4), size=(0.4, 0.2, 0)),
                            medium=lib.PEC2D) for x in (-0.35, 0.35)]
    return _simulation(lib, structures=[*_simulation(lib).structures, *strips], lumped_elements=[
        lib.LumpedResistor(center=(0, -0.51, 0.4), size=(0.3, 0.2, 0), voltage_axis=0, name="a",
                           resistance=60),
        lib.LinearLumpedElement(center=(0.4, 0.31, -0.5), size=(0, 0.2, 0.4), voltage_axis=2, name="b",
                                network=lib.RLCNetwork(resistance=60), dist_type="laterally_only"),
        lib.CoaxialLumpedResistor(center=(-0.4, 0.3, -0.5), outer_diameter=0.5, inner_diameter=0.2,
                                  normal_axis=2, resistance=60, name="c")])


def networks(lib):
    """Circuits whose reactances are some ten ohms at 200 THz, one inside the block. No inductance
    stands alone in a branch: the client gives such a one a small loss, which OpenEM leaves out."""
    values = dict(resistance=40, capacitance=1e-17)
    return _simulation(lib, lumped_elements=[
        lib.LinearLumpedElement(center=(0.06, 0, 0.12), size=(0.2, 0.3, 0), voltage_axis=1, name="a",
                                network=lib.RLCNetwork(inductance=2e-14, **values)),
        lib.LinearLumpedElement(center=(0.4, 0.31, -0.5), size=(0, 0.2, 0.4), voltage_axis=2, name="b",
                                network=lib.RLCNetwork(network_topology="parallel", **values))])


CASES = [plane_wave, slanted_wave, beam, slanted_beam, elliptic_beam, total_field_box, slanted_box,
         current_sheet, pixels, dispersive, poles, shapes, full_tensor, sheet, conducting_sheet,
         upright_sheet, modulated, resonant_pixels, pixels_of_poles, pixels_per_axis, priorities, bent_edges,
         copies, open_metal, given_fields, broad_pulse, sampled_pulse, step, far_fields,
         resistors, networks]


#: Largest relative difference, 1e-9 where nothing is said. The average over a cell that an outline
#: of many short edges cuts moves by 1e-6 when its corners move by their last bit.
TOLERANCE = {bent_edges: 1e-5}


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
def test_both_libraries_give_the_same_scene(make, monkeypatch, request):
    if make is broad_pulse:                    # the client leaves this pulse to its add-on
        request.getfixturevalue("add_on")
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
    far = {path: v for path, v in apart.items() if v > TOLERANCE.get(make, 1e-9)
           # the phase of the wave of a box source, which starts half a cell apart
           and not (".column.origin" in path or path.endswith(".column.drive"))}
    # a component that is zero but for rounding has no scale of its own
    for path in list(far):
        group = [np.nanmax(np.abs(b.astype(complex))) for q, b in theirs.items()
                 if q.rsplit(".", 1)[0] == path.rsplit(".", 1)[0] and b.shape == theirs[path].shape
                 and q.rsplit(".", 1)[-1][:1] == path.rsplit(".", 1)[-1][:1]]
        if np.nanmax(np.abs(ours[path] - theirs[path])) <= 1e-12 * max(group):
            del far[path]
    assert not far, far


def test_a_closed_box_of_ours_lies_on_the_lines_of_the_grid():
    """What a box takes up is a small difference: its faces stand where the grid has the field. A box
    of Tidy3D's stays where it is."""
    def faces(lib, size):
        sim = _simulation(lib, monitors=[lib.FluxMonitor(
            name="e", center=(0, 0, 0), size=size, freqs=[F0], exclude_surfaces=("x-",))])
        sc = scene.from_simulation(sim)
        return sc, sc.flux_monitors

    asked = np.array([1.03, 0.94, 1.11])
    sc, ours = faces(em, tuple(asked))
    lines = [axis.edges * 1e6 for axis in sc.grid.axes]
    assert [(m.axis, m.normal_dir) for m in ours] == [(0, 1), (1, -1), (1, 1), (2, -1), (2, 1)]
    for m in ours:
        assert m.in_place
        for d, (low, high) in zip([d for d in range(3) if d != m.axis], m.t_bounds):
            for end, wanted in ((low * 1e6, -asked[d] / 2), (high * 1e6, asked[d] / 2)):
                assert np.abs(lines[d] - end).min() < 1e-9 and abs(end - wanted) <= 0.0251
    theirs = faces(td, tuple(asked))[1]
    assert not any(m.in_place for m in theirs)
    assert np.allclose([m.t_bounds[1][1] * 2e6 for m in theirs], asked[[2, 2, 2, 1, 1]])
    with pytest.raises(ValueError, match="thinner than a cell along y"):
        faces(em, (1.0, 0.01, 1.0))
