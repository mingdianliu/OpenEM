# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Perfect magnetic conductors: no magnetic field inside them."""
import numpy as np
import pytest

import openem
from openem import em, scene

F0 = 2.0e14
DL = 0.05


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))


def dipole(z, component, sign=1):
    return em.PointDipole(center=(0, 0, z), polarization=component, source_time=em.GaussianPulse(
        freq0=F0, fwidth=6e13, phase=0.0 if sign > 0 else np.pi))


def simulation(low, sources, structures=(), sides=None, monitors=None):
    """The domain from ``low`` to 1 um along z, with grid lines on the multiples of a cell."""
    return em.Simulation(
        center=(0, 0, 0.5 * (1.0 + low)), size=(1.0, 1.0, 1.0 - low), run_time=5e-14,
        structures=structures, sources=sources, grid_spec=em.GridSpec.uniform(dl=DL),
        boundary_spec=em.BoundarySpec(x=sides or em.Boundary.pml(), y=sides or em.Boundary.pml(),
                                      z=em.Boundary.pml()),
        monitors=monitors or [em.FieldTimeMonitor(name="t", center=(0.1, 0.15, 0.4), size=(0, 0, 0),
                                                  interval=1)])


def ground(medium=em.PMC):
    return em.Structure(medium=medium, geometry=em.Box(center=(0, 0, -5.0), size=(em.inf, em.inf, 10.0)))


@pytest.mark.parametrize("component, sign", [("Ex", 1), ("Ez", -1), ("Hy", -1), ("Hz", 1)])
def test_a_source_over_a_magnetic_wall_and_its_mirror_image(component, sign):
    """Over a wall the field is that of the source and its image. The wall is where the H along it
    is zero, half a cell under the surface, and the image a cell further than the source."""
    normal = component[1] == "z"
    height = 0.2 if (component[0] == "E") != normal else 0.225       # on a position of the grid
    over = openem.run(simulation(-0.6, [dipole(height, component)], [ground()]))
    pair = openem.run(simulation(-1.0 - DL, [dipole(height, component),
                                             dipole(-height - DL, component, sign)]))
    n = over["t"].Ex.shape[-1]
    fields = [np.stack([np.asarray(getattr(d["t"], c)).ravel()[:n] for c in
                        (("Ex", "Ey", "Ez") if component[0] == "E" else ("Hx", "Hy", "Hz"))])
              for d in (over, pair)]
    assert np.abs(fields[0] - fields[1]).max() < 1e-5 * np.abs(fields[1]).max()
    assert np.abs(fields[1]).max() > 0


def test_no_field_gets_in_and_other_conductors_keep_theirs():
    from openem import cpu_solver
    plate = em.Structure(medium=em.PEC, geometry=em.Box(center=(0, 0, 0.6), size=(0.4, 0.4, 0.1)))
    cover = em.Structure(medium=em.Medium(permittivity=2.0),
                         geometry=em.Box.from_bounds((-0.21, -0.21, -0.21), (0.21, 0.21, 0.0)))
    sc = scene.from_simulation(simulation(-0.6, [dipole(0.2, "Ex")], [ground(), plate, cover]))
    f = cpu_solver.run(sc, num_steps=300, use_shutoff=False, verbose=False, return_fields=True).fields
    z = 0.5 * (sc.grid.axes[2].edges[1:] + sc.grid.axes[2].edges[:-1]) * 1e6
    x = 0.5 * (sc.grid.axes[0].edges[1:] + sc.grid.axes[0].edges[:-1]) * 1e6
    beside = np.abs(x) > 0.25                       # the cover, listed later, has the middle
    for c in ("Hx", "Hy", "Hz"):
        deep = z < -DL if c == "Hz" else z < 0      # Hz at the surface points out of it
        assert not np.any(f[c][beside][:, :, deep]) and np.any(f[c][~beside][:, :, deep])
    assert sc.pec_ex is not None and not np.any(f["Ex"].reshape(-1)[sc.pec_ex])


def test_scene_file_and_refusals(tmp_path):
    from openem import serialize
    sc = scene.from_simulation(simulation(-0.6, [dipole(0.2, "Ex")], [ground()]))
    back = serialize.load(serialize.save(sc, tmp_path / "scene.npz"))
    np.testing.assert_array_equal(back.conformal.gains(), np.full(back.conformal.n_face, -1.0))
    np.testing.assert_array_equal(back.conformal.face_cell, sc.conformal.face_cell)
    with pytest.raises(NotImplementedError, match="background"):
        scene.from_simulation(simulation(-0.6, [dipole(0.2, "Ex")]).updated_copy(medium=em.PMC))
    modes = em.ModeMonitor(name="m", center=(0, 0, 0.1), size=(0.4, 0, 0.6), freqs=[F0])
    with pytest.raises(NotImplementedError, match="modes"):
        scene.from_simulation(simulation(-0.6, [dipole(0.2, "Ex")], [ground()], monitors=[modes]))


def test_objects_of_tidy3d():
    td = pytest.importorskip("tidy3d")
    td.config.logging.level = "ERROR"
    own = simulation(-0.6, [dipole(0.2, "Ex")], [ground()])
    theirs = td.Simulation(
        center=own.center, size=own.size, run_time=own.run_time,
        structures=[td.Structure(geometry=td.Box(center=(0, 0, -5), size=(td.inf, td.inf, 10)),
                                 medium=td.PMC)],
        sources=[td.PointDipole(center=(0, 0, 0.2), polarization="Ex",
                                source_time=td.GaussianPulse(freq0=F0, fwidth=6e13))],
        grid_spec=td.GridSpec.uniform(dl=DL), boundary_spec=td.BoundarySpec.all_sides(td.PML()))
    a, b = (scene.from_simulation(s) for s in (own, theirs))
    for name in ("face_comp", "face_cell", "face_part"):
        np.testing.assert_array_equal(getattr(a.conformal, name), getattr(b.conformal, name))
    np.testing.assert_array_equal(a.eps_ex, b.eps_ex)


@pytest.mark.parametrize("sides", [None, em.Boundary.bloch(0.1)])
def test_gpu_solver(sides):
    pytest.importorskip("cupy")
    from openem import cpu_solver, solver
    sc = scene.from_simulation(simulation(-0.6, [dipole(0.2, "Ex")], [ground()], sides=sides))
    fields = [run(sc, num_steps=150, use_shutoff=False, verbose=False, return_fields=True).fields
              for run in (solver.run, cpu_solver.run)]
    top = max(np.abs(v).max() for k, v in fields[1].items() if k[0] == "E")
    for c in ("Ex", "Ey", "Ez"):
        assert np.abs(np.asarray(fields[0][c]) - fields[1][c]).max() < 5e-6 * top
