# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Periodic boundaries with a phase shift from one cell to the next, from a ``td.Simulation`` to
the results, on both solvers.

**A plane wave at an angle on one interface**, against the Fresnel coefficients: the wave is
injected as a profile on one plane, the phase shift of the boundaries is the one the wave has
across the period, and the fields are complex.

**The same over a band.** The phase shift of the boundaries is fixed, so at another frequency
the wave has another angle, ``sin(theta) = sin(theta0) f0 / f``, and a profile that is right at
``f0`` alone sends part of the pulse backwards. With the band in the attributes of the simulation
the source carries the profile of every frequency (openem/oblique.py), and the reflection follows
the Fresnel coefficients at the angle of each frequency.

**Ports in a cell of an infinite array.** A cell with a phase shift of ``2 pi q / N`` between
neighbours is every ``N``-th cell of an array whose elements are driven with that delay from one
to the next. Its S-parameters therefore follow from the couplings in a row of ``N`` cells with
plain periodic ends, of which one cell is driven: with ports ``X`` and ``Y`` of the cell,

    S_XY(shift) = sum over m of S[X of cell m, Y of cell 0] * exp(+j m shift)

This is an identity of the discrete equations, so the two sides agree to the accuracy of the two
records, and it fixes the sign of the shift: with the wrong sign the couplings to the left and to
the right neighbour would be swapped.

Every test runs on the GPU solver where cupy is installed and on the numpy solver everywhere.
"""
from __future__ import annotations

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem import oblique, rf  # noqa: E402
from openem import scene as scene_mod  # noqa: E402
from openem.nb import backend  # noqa: E402
from openem.ports import LumpedPort  # noqa: E402


@pytest.fixture(autouse=True, params=["gpu", "cpu"])
def engine(request, tmp_path, monkeypatch):
    """The solver a test runs on, and a working directory of its own."""
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    return request.param


def _solve(sc, engine):
    """One scene on the solver under test."""
    if engine == "cpu":
        from openem import cpu_solver
        return cpu_solver.run(sc, verbose=False)
    from openem import solver
    return solver.run(sc, verbose=False)


# ------------------------------------------------------------ a plane wave at an angle

F0, N1, N2, DL = 2e14, 1.0, 1.5, 0.02


def _interface(theta: float, pol: float, interface: bool, band=None, layers: int = 12):
    """Two cells deep in y, a period of twenty cells in x, absorbers of ``layers`` cells in z;
    the upper half is glass when ``interface``. With ``band`` (lowest, highest frequency) the
    pulse covers it, the monitors take five frequencies across it and the source holds over it;
    without, everything is at ``F0``."""
    lx = 20 * DL
    shift = N1 * np.sin(theta) * lx * F0 / td.C_0             # turns of phase across the period
    glass = td.Structure(geometry=td.Box(center=(0, 0, 1.0), size=(td.inf, td.inf, 2.0)),
                         medium=td.Medium(permittivity=N2 ** 2))
    width = 0.1 * F0 if band is None else oblique.pulse_width(*band, theta)
    # Tidy3D refuses its own handling of a band (num_freqs) for a pulse this narrow
    wave = td.PlaneWave(center=(0, 0, -0.8), size=(td.inf, td.inf, 0), direction="+",
                        source_time=td.GaussianPulse(freq0=F0, fwidth=width),
                        angle_theta=theta, angle_phi=0.0, pol_angle=pol,
                        **({} if band is None else {"num_freqs": 1}))
    freqs = [F0] if band is None else list(np.linspace(*band, 5))
    planes = [td.FieldMonitor(center=(0, 0, z), size=(td.inf, td.inf, 0), freqs=freqs, name=name)
              for name, z in (("behind", -1.3), ("before", -0.3), ("inside", 1.6))]
    return td.Simulation(
        size=(lx, 2 * DL, 4.0), grid_spec=td.GridSpec.uniform(dl=DL),
        structures=[glass] if interface else [], sources=[wave], monitors=planes,
        run_time=8e-13, medium=td.Medium(permittivity=N1 ** 2),
        boundary_spec=td.BoundarySpec(
            x=td.Boundary.bloch(bloch_vec=shift), y=td.Boundary.periodic(),
            z=td.Boundary(minus=td.PML(num_layers=layers), plus=td.PML(num_layers=layers))),
        # over a band the run goes on until the slow, weak end of the pulse has left as well
        **({} if band is None else {"attrs": {"openem": {oblique.BAND: list(band)}},
                                    "shutoff": 1e-7}))


def _power(res, name: str, f: int = 0) -> float:
    """Power through a field monitor across z, towards +z, at its frequency number ``f``."""
    ph = res.field_phasors[name]
    ex, ey, hx, hy = ph[0, f], ph[1, f], ph[3, f], ph[4, f]
    return float(np.sum(0.5 * np.real(ex * np.conj(hy) - ey * np.conj(hx))))


def _fresnel(theta: float) -> dict:
    """Power reflection of the interface for the two polarizations at the angle ``theta``."""
    c1, c2 = np.cos(theta), np.sqrt(1 - (N1 * np.sin(theta) / N2) ** 2)
    return {"s": ((N1 * c1 - N2 * c2) / (N1 * c1 + N2 * c2)) ** 2,
            "p": ((N2 * c1 - N1 * c2) / (N2 * c1 + N1 * c2)) ** 2}


@pytest.mark.parametrize("pol, name", [(np.pi / 2, "s"), (0.0, "p")])
def test_a_plane_wave_at_an_angle_reflects_as_fresnel_says(pol, name, engine):
    theta = np.pi / 6
    empty = _solve(scene_mod.from_simulation(_interface(theta, pol, False)), engine)
    incident = _power(empty, "before")
    assert incident > 0
    # nothing goes backwards from the source plane
    assert abs(_power(empty, "behind")) < 1e-5 * incident
    full = _solve(scene_mod.from_simulation(_interface(theta, pol, True)), engine)
    r, t = -_power(full, "behind") / incident, _power(full, "inside") / incident
    want = _fresnel(theta)[name]
    print(f"PERIODIC|{engine}|fresnel {name}|R {r:.5f} want {want:.5f} R+T {r + t:.6f}")
    assert abs(r - want) < 0.012 * want + 1e-4
    assert abs(r + t - 1) < 1e-3


def test_a_plane_wave_at_an_angle_holds_over_a_band(engine):
    """45 degrees at the centre of a band of 14 per cent to either side, which is 55 degrees at
    its low end and 38 at its high end, with both polarizations in the wave: nothing goes
    backwards from the source plane at any frequency, and the interface reflects as the Fresnel
    coefficients say at the angle of each frequency."""
    theta, pol = np.pi / 4, np.radians(35.0)
    band = (0.86 * F0, 1.14 * F0)
    # the absorbers take the wave at its steepest, 55 degrees
    empty = _solve(scene_mod.from_simulation(_interface(theta, pol, False, band, 18)), engine)
    full = _solve(scene_mod.from_simulation(_interface(theta, pol, True, band, 18)), engine)
    found = []
    for n, f in enumerate(np.linspace(*band, 5)):
        incident = _power(empty, "before", n)
        assert incident > 0
        back = abs(_power(empty, "behind", n)) / incident
        r, t = -_power(full, "behind", n) / incident, _power(full, "inside", n) / incident
        angle = oblique.angle(f, F0, theta)
        both = _fresnel(angle)
        want = np.cos(pol) ** 2 * both["p"] + np.sin(pol) ** 2 * both["s"]
        print(f"PERIODIC|{engine}|band {f / F0:.2f}|{np.degrees(angle):.1f} deg|back {back:.1e}"
              f"|R {r:.5f} want {want:.5f} R+T {r + t:.6f}")
        found.append((back, abs(r - want) / want, abs(r + t - 1)))
    assert max(v[0] for v in found) < 1e-5
    assert max(v[1] for v in found) < 0.012
    assert max(v[2] for v in found) < 1e-3


# ------------------------------------------------------------ ports in a cell of an array

MM = 1e3                         # um
CELL = (16.0, 8.0)               # mm, the period along x and y
FREQS = np.linspace(3e9, 9e9, 13)


def _array(cells: int, shift: float = 0.0):
    """``cells`` equal cells in a row along x over a conducting floor: in each a strip two
    millimetres above the floor, off the middle of the cell. ``shift`` is the phase between the
    two ends of the row in turns."""
    lx = cells * CELL[0]
    strips = [td.Structure(
        geometry=td.Box(center=((m - (cells - 1) / 2) * CELL[0] * MM - 1.0 * MM, 0.0, 2.0 * MM),
                        size=(8.0 * MM, 2.0 * MM, 0.0)),
        medium=td.PECMedium()) for m in range(cells)]
    x = td.Boundary.bloch(bloch_vec=shift) if shift else td.Boundary.periodic()
    return td.Simulation(
        center=(0.0, 0.0, 6.0 * MM), size=(lx * MM, CELL[1] * MM, 12.0 * MM),
        grid_spec=td.GridSpec.uniform(dl=1.0 * MM), run_time=6e-9, shutoff=1e-7,
        structures=strips, medium=td.Medium(permittivity=1.0),
        subpixel=td.SubpixelSpec(pec=td.Staircasing()),
        boundary_spec=td.BoundarySpec(
            x=x, y=td.Boundary.periodic(),
            z=td.Boundary(minus=td.PECBoundary(), plus=td.PML())))


def _feeds(cells: int) -> list:
    """Two ports per cell, from the floor to the two ends of its strip: ``A`` at the left end
    and ``B`` at the right end, with different impedances."""
    out = []
    for m in range(cells):
        x0 = (m - (cells - 1) / 2) * CELL[0] * MM - 1.0 * MM
        for name, dx, r in (("A", -4.0, 50.0), ("B", +4.0, 80.0)):
            out.append(LumpedPort(f"{name}{m}", (x0 + dx * MM, 0.0, 1.0 * MM),
                                  (0.0, 2.0 * MM, 2.0 * MM), voltage_axis=2, impedance=r))
    return out


@pytest.mark.parametrize("q", [1, 2])
def test_ports_of_a_cell_with_a_phase_shift_follow_from_a_row_of_cells(q, engine):
    cells = 4
    shift = 2 * np.pi * q / cells
    row = rf.solve(_array(cells), _feeds(cells), FREQS, drive=["A0", "B0"], verbose=False)
    one = rf.solve(_array(1, shift=q / cells), _feeds(1), FREQS, verbose=False)
    for j, y in enumerate("AB"):
        for i, x in enumerate("AB"):
            want = sum(row.s_param(f"{x}{m}", f"{y}0") * np.exp(1j * m * shift)
                       for m in range(cells))
            got = one.s_param(f"{x}0", f"{y}0")
            err = float(np.max(np.abs(got - want)))
            print(f"PERIODIC|{engine}|array q={q} S{x}{y}|max difference {err:.2e}, "
                  f"largest |S| {np.max(np.abs(want)):.3f}")
            assert err < 2e-3
    if q == 1:
        # the sign of the shift matters here: the other sign gives another S_BA
        other = sum(row.s_param(f"B{m}", "A0") * np.exp(-1j * m * shift) for m in range(cells))
        assert np.max(np.abs(other - one.s_param("B0", "A0"))) > 0.05
