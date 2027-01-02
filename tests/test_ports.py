# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Lumped ports: where a port lands on the grid, what it adds to the scene, and the arithmetic
that turns port voltages into S-parameters.

Everything here runs without a GPU. The solver-side checks (a matched line, a shorted stub) are in
tests/test_ports_solver.py.
"""

import numpy as np
import pytest

from openem import ports, rf
from openem.grid import Axis, Grid, ravel_cells
from openem.ports import LumpedPort

UM = 1e-6


def _grid(nx=8, ny=10, nz=6, bx=("PML", "PML"), by=("PML", "PML"), bz=("PML", "PML")):
    """A mildly non-uniform grid; edges in metres, origin at the low corner."""
    def edges(n, d0):
        d = d0 * (1.0 + 0.15 * np.sin(np.arange(n)))
        return np.concatenate([[0.0], np.cumsum(d)])
    return Grid(x=Axis(edges(nx, 10 * UM), *bx), y=Axis(edges(ny, 8 * UM), *by),
                z=Axis(edges(nz, 5 * UM), *bz))


def _port_between(grid, ix, iy, kz, name="p", r=50.0):
    """A port with voltage axis z from edge indices ``ix=(i0,i1)``, ``iy``, ``kz=(k0,k1)``."""
    ex, ey, ez = (np.asarray(a.edges) / UM for a in grid.axes)
    x0, x1 = ex[ix[0]], ex[ix[1]]
    y0, y1 = (ey[iy], ey[iy]) if np.isscalar(iy) else (ey[iy[0]], ey[iy[1]])
    z0, z1 = ez[kz[0]], ez[kz[1]]
    return LumpedPort(name=name, center=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
                      size=(x1 - x0, y1 - y0, z1 - z0), voltage_axis=2, impedance=r)


def test_port_validation():
    with pytest.raises(ValueError, match="voltage axis"):
        LumpedPort("p", (0, 0, 0), (1, 0, 0), voltage_axis=2)
    with pytest.raises(ValueError, match="impedance"):
        LumpedPort("p", (0, 0, 0), (1, 0, 1), voltage_axis=2, impedance=0.0)
    with pytest.raises(ValueError, match="voltage_axis"):
        LumpedPort("p", (0, 0, 0), (1, 0, 1), voltage_axis=3)
    p = LumpedPort("p", (0, 1, 2), (3, 0, 4), voltage_axis=2, impedance=75)
    assert LumpedPort.from_dict(p.as_dict()) == p


def test_locate_sheet_cells_and_weights():
    g = _grid()
    port = _port_between(g, ix=(2, 5), iy=4, kz=(1, 4))
    c = ports.locate(g, port)
    assert c.axis == 2
    assert c.lo == (2, 4, 1) and c.n == (4, 1, 3)
    # inner columns carry their whole dual cell, the two end columns the inner half
    dlx = np.asarray(g.x.dl)
    want = np.array([dlx[2] / 2, (dlx[2] + dlx[3]) / 2, (dlx[3] + dlx[4]) / 2, dlx[4] / 2])
    np.testing.assert_allclose(c.frac[:, 0, 0], want / want.sum(), rtol=1e-13)
    np.testing.assert_allclose(c.frac.sum(axis=(0, 1)), 1.0, rtol=1e-13)   # per cross-section
    np.testing.assert_allclose(c.dl, np.asarray(g.z.dl)[1:4], rtol=0)
    np.testing.assert_allclose(c.area[:, 0, 0],
                               np.asarray(g.x.dl_dual)[2:6] * np.asarray(g.y.dl_dual)[4], rtol=1e-13)
    assert c.indices().shape == (12, 3)
    assert c.indices()[0].tolist() == [2, 4, 1] and c.indices()[-1].tolist() == [5, 4, 3]


def test_locate_wire_and_block():
    g = _grid()
    wire = _port_between(g, ix=(3, 3), iy=5, kz=(0, 2))
    c = ports.locate(g, wire)
    assert c.n == (1, 1, 2) and c.frac.ravel().tolist() == [1.0, 1.0]
    block = _port_between(g, ix=(2, 4), iy=(3, 6), kz=(2, 3))
    c = ports.locate(g, block)
    assert c.n == (3, 4, 1)
    np.testing.assert_allclose(c.frac.sum(), 1.0, rtol=1e-13)


def test_total_conductance_and_current_are_exact():
    """Whatever the grid and the shape, the resistor carries 1/R in total and the source 1/R
    amperes per volt: sum over a cross-section of sigma * A / H and of J * A."""
    g = _grid()
    for port in (_port_between(g, (2, 5), 4, (1, 4), r=50.0),
                 _port_between(g, (3, 3), 5, (0, 2), r=75.0),
                 _port_between(g, (2, 4), (3, 6), (2, 5), r=120.0)):
        c = ports.locate(g, port)
        sig = ports.resistor_sigma(c, port.impedance)
        # every cell of a column is a resistor dl/(sigma A); a column is their series connection
        r_col = (c.dl.reshape(1, 1, -1) / (sig * c.area)).sum(axis=2)
        np.testing.assert_allclose((1.0 / r_col).sum(), 1.0 / port.impedance, rtol=1e-12)
        cur = ports.source_coef(c, port.impedance) * c.area
        np.testing.assert_allclose(cur.sum(axis=(0, 1)), 1.0 / port.impedance, rtol=1e-12)
        # a uniform field E gives V = -E H
        np.testing.assert_allclose((c.voltage_weights() * 3.0).sum(), -3.0 * c.height, rtol=1e-12)


def test_locate_refuses_what_does_not_fit():
    g = _grid()
    ex, ey, ez = (np.asarray(a.edges) / UM for a in g.axes)
    with pytest.raises(ValueError, match="outside the simulation domain"):
        ports.locate(g, LumpedPort("p", (ex[-1] + 50, ey[4], ez[2]), (0, 0, 5), 2))
    with pytest.raises(ValueError, match="thinner than one cell"):
        ports.locate(g, LumpedPort("p", (ex[3], ey[4], ez[2] + 0.2), (0, 0, 0.5), 2))
    with pytest.raises(ValueError, match="outer boundary"):
        ports.locate(g, _port_between(g, (0, 3), 4, (1, 3)))
    with pytest.raises(ValueError, match="outer boundary"):
        ports.locate(g, _port_between(g, (3, 8), 4, (1, 3)))
    with pytest.raises(ValueError, match="narrower than one cell"):
        ports.locate(g, LumpedPort("p", (ex[3] + 0.5, ey[4], (ez[1] + ez[3]) / 2),
                                   (1.0, 0, ez[3] - ez[1]), 2))


def test_zero_size_snaps_to_the_nearest_grid_line():
    """A port with zero size on an axis sits on a grid line of that axis; anywhere else it goes to
    the nearest one, which is how Tidy3D places a plane too."""
    g = _grid()
    ex, ey, ez = (np.asarray(a.edges) / UM for a in g.axes)
    mid = (ey[4] + ey[5]) / 2
    for y, want in ((mid - 1e-3, 4), (mid + 1e-3, 5), (ey[5], 5)):
        c = ports.locate(g, LumpedPort("p", (ex[3], y, (ez[1] + ez[3]) / 2),
                                       (0, 0, ez[3] - ez[1]), 2))
        assert c.lo == (3, want, 1) and c.n == (1, 1, 2)


def test_locate_periodic_full_period():
    g = _grid(bx=("Periodic", "Periodic"))
    port = _port_between(g, (0, 8), 4, (1, 3))
    c = ports.locate(g, port)
    assert c.lo[0] == 0 and c.n[0] == 8
    np.testing.assert_allclose(c.frac[:, 0, 0], np.asarray(g.x.dl_dual) / np.sum(g.x.dl), rtol=1e-13)
    with pytest.raises(ValueError, match="outer boundary"):
        ports.locate(g, _port_between(g, (3, 8), 4, (1, 3)))


def test_check_cells_refuses_conductor_and_special_cells():
    g = _grid()
    port = _port_between(g, (2, 5), 4, (1, 4))
    c = ports.locate(g, port)
    flat = ravel_cells(*c.indices().T.astype(np.int64), g.shape)
    empty = np.empty(0, np.int64)
    ports.check_cells(g, port, c, {"ex": empty, "ey": empty, "ez": empty}, {})
    with pytest.raises(ValueError, match="inside a perfect conductor"):
        ports.check_cells(g, port, c, {"ex": empty, "ey": empty, "ez": flat[:2]}, {})
    with pytest.raises(NotImplementedError, match="time-varying"):
        ports.check_cells(g, port, c, None, {"a time-varying medium": flat[3:4]})


def test_terminal_report_counts_columns_on_conductors():
    g = _grid()
    port = _port_between(g, (2, 5), 4, (1, 4))
    c = ports.locate(g, port)
    ny, nz = g.shape[1], g.shape[2]
    # a PEC plate in the plane z = edge 1 under the whole port: Ex at (i, 4, 1) for i = 1..5
    plate = np.array([(i * ny + 4) * nz + 1 for i in range(1, 6)], dtype=np.int64)
    empty = np.empty(0, np.int64)
    lo, hi = ports.terminal_report(g, c, {"ex": plate, "ey": empty, "ez": empty})
    assert (lo, hi) == (4, 0)
    assert ports.terminal_report(g, c, None) == (0, 0)
    # a PEC wall of the domain is a conductor too: a ground plane given as the boundary
    g = _grid(bz=("PECBoundary", "PML"))
    c = ports.locate(g, _port_between(g, (2, 5), 4, (0, 4)))
    assert ports.terminal_report(g, c, None) == (4, 0)
    plate = np.array([(i * ny + 4) * nz + 4 for i in range(1, 6)], dtype=np.int64)
    assert ports.terminal_report(g, c, {"ex": plate, "ey": empty, "ez": empty}) == (4, 4)
    g = _grid(bz=("PML", "PECBoundary"))
    c = ports.locate(g, _port_between(g, (2, 5), 4, (3, nz)))
    assert ports.terminal_report(g, c, None) == (0, 4)


def test_parse_attrs():
    p = LumpedPort("a", (0, 0, 0), (1, 0, 1), 2)
    q = LumpedPort("b", (5, 0, 0), (1, 0, 1), 2)
    got, drive = ports.parse_attrs({"openem": {"ports": [p.as_dict(), q.as_dict()], "drive": "b"}})
    assert got == [p, q] and drive == "b"
    assert ports.parse_attrs(None) == ([], None)
    assert ports.parse_attrs({"other": 1}) == ([], None)
    with pytest.raises(ValueError, match="unique"):
        ports.parse_attrs({"openem": {"ports": [p.as_dict(), p.as_dict()]}})
    with pytest.raises(ValueError, match="not among"):
        ports.parse_attrs({"openem": {"ports": [p.as_dict()], "drive": "zz"}})
    got, drive = ports.parse_attrs({"openem": {"ports": [p.as_dict(), q.as_dict()],
                                               "drive": ["a", "b"]}})
    assert drive == ("a", "b") and ports.driven_names(drive) == ("a", "b")
    assert ports.driven_names(None) == () and ports.driven_names("b") == ("b",)
    with pytest.raises(ValueError, match="not among"):
        ports.parse_attrs({"openem": {"ports": [p.as_dict()], "drive": ["a", "zz"]}})


# ---------------------------------------------------------------------------------------------
# The S-parameter arithmetic against a line simulated here, in numpy, with the same leapfrog
# scheme: a port across an ideal two-plate line sees the two halves of the line in parallel.
# ---------------------------------------------------------------------------------------------

EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi
C0 = 1.0 / np.sqrt(EPS0 * MU0)
ETA0 = np.sqrt(MU0 / EPS0)


def _line_run(r_port, z0, loads=None, n=400, jp=200, steps=6000, f0=5e9, fw=2e9, stub=None,
              dy=1e-4, vs=None):
    """1D line along y, plates ``h`` apart along z and ``w`` wide along x. One driven port at node
    ``jp``; ``loads`` are ``(node, R)`` terminations. ``stub`` shorts the line at that node.
    ``vs`` replaces the built-in source pulse by given samples at the half steps.

    Runs at the magic time step ``dy / c``, where the scheme has no numerical dispersion and the
    one-way boundary ``E[0] <- E[1]`` is exact.

    Returns ``(t, v_ports, t_half, vs_half, dt)`` with ``v_ports[0]`` the driven port.
    """
    dt = dy / C0
    steps = steps if vs is None else len(vs)
    h = 1e-3
    w = h * ETA0 / z0                       # Z0 = eta0 h / w
    nodes = [(jp, r_port)] + list(loads or [])
    sigma = np.zeros(n + 1)
    for j, r in nodes:
        sigma[j] = h / (r * w * dy)         # one column, area w * dy, height h
    ca = (1 - sigma * dt / (2 * EPS0)) / (1 + sigma * dt / (2 * EPS0))
    cb = (dt / EPS0) / (1 + sigma * dt / (2 * EPS0))
    ez = np.zeros(n + 1)
    hx = np.zeros(n)
    t_half = (np.arange(steps) + 0.5) * dt
    tau = 1.0 / (2 * np.pi * fw)
    if vs is None:
        vs = np.exp(-((t_half - 5 * tau) ** 2) / (2 * tau ** 2)) * np.cos(2 * np.pi * f0 * t_half)
    v = np.zeros((len(nodes), steps + 1))
    for step in range(steps):
        hx -= dt / (MU0 * dy) * (ez[1:] - ez[:-1])
        left, right = ez[1], ez[n - 1]
        curl = np.zeros(n + 1)
        curl[1:n] = -(hx[1:] - hx[:-1]) / dy
        ez = ca * ez + cb * curl
        ez[jp] -= cb[jp] * vs[step] / (r_port * w * dy)
        ez[0], ez[n] = left, right
        if stub is not None:
            ez[stub] = 0.0
        for m, (j, _) in enumerate(nodes):
            v[m, step + 1] = -ez[j] * h
    return np.arange(steps + 1) * dt, v, t_half, vs, dt


def _s_from_run(t, v, t_half, vs, r, freqs, driven=0):
    v_bar = ports.transform(ports.half_step_average(v), t_half, freqs)
    vs_hat = ports.transform(vs, t_half, freqs)
    return ports.s_column(v_bar, vs_hat, np.asarray(r, float), driven), v_bar, vs_hat


def test_s11_of_a_port_across_a_matched_line_is_exact():
    """The port sees Z0/2. At the magic time step the numpy line is exact, so the reflection
    coefficient has to come out at (Z0/2 - R)/(Z0/2 + R) to rounding."""
    freqs = np.linspace(3.5e9, 6.5e9, 13)
    for z0, r in ((100.0, 50.0), (60.0, 50.0), (377.0, 75.0)):
        t, v, th, vs, _ = _line_run(r, z0)
        s, v_bar, vs_hat = _s_from_run(t, v, th, vs, [r], freqs)
        want = (z0 / 2 - r) / (z0 / 2 + r)
        np.testing.assert_allclose(s[0], want, atol=2e-9)
        np.testing.assert_allclose(ports.input_impedance(v_bar[0], vs_hat, r), z0 / 2, rtol=2e-8)


def test_the_half_step_average_is_what_makes_it_exact():
    """Leaving the average out (using V[n+1] against Vs[n+1/2]) breaks the identity at the level
    of pi f dt, which is what a wrong time alignment in the solver would look like."""
    freqs = np.array([5e9])
    t, v, th, vs, dt = _line_run(50.0, 60.0)
    wrong = ports.transform(v[:, 1:], th, freqs)
    vs_hat = ports.transform(vs, th, freqs)
    s_wrong = ports.s_column(wrong, vs_hat, np.array([50.0]), 0)[0, 0]
    want = (30.0 - 50.0) / (30.0 + 50.0)
    assert abs(s_wrong - want) > 0.2 * np.pi * 5e9 * dt


def test_a_voltage_sampled_every_few_steps_gives_the_same_transform():
    """``sampled_average_transform`` against the record of every step: identical when every step
    is sampled, and equal to the accuracy of the sampling when the samples are several steps
    apart and the voltage has nothing near half the sampling rate."""
    dt, n = 2.0e-13, 40_001
    t = np.arange(n) * dt
    freqs = np.linspace(1e9, 9e9, 17)
    # two pulses of the kind a port sees: a carrier inside the band under a Gaussian envelope
    v = np.stack([np.exp(-0.5 * ((t - 1.5e-9) / 2.5e-10) ** 2) * np.cos(2 * np.pi * 5e9 * t),
                  np.exp(-0.5 * ((t - 3.0e-9) / 4.0e-10) ** 2) * np.sin(2 * np.pi * 3e9 * t)])
    want = ports.transform(ports.half_step_average(v), t[:-1] + 0.5 * dt, freqs)
    np.testing.assert_allclose(ports.sampled_average_transform(v, t, dt, freqs), want,
                               rtol=0, atol=1e-9 * np.max(np.abs(want)))
    # the last has the fewest samples that attach takes for the first pulse, whose deviation is 0.64 GHz
    top = 5e9 + rf.SPECTRUM_REACH / (2 * np.pi * 2.5e-10)
    fewest = int(1 / (rf.SAMPLES_PER_PERIOD * top * dt))
    assert fewest > 200
    for every in (2, 8, 50, fewest):
        got = ports.sampled_average_transform(v[:, ::every], t[::every], dt, freqs)
        assert np.max(np.abs(got - want)) < 1e-9 * np.max(np.abs(want)), every
    # a record that ends while the voltage is still there: the end terms keep it right
    cut = 9_001                                                 # the first pulse at half its peak
    want = ports.transform(ports.half_step_average(v[:, :cut]), t[:cut - 1] + 0.5 * dt, freqs)
    got = ports.sampled_average_transform(v[:, :cut:8], t[:cut:8], dt, freqs)
    assert np.max(np.abs(got - want)) < 2e-4 * np.max(np.abs(want))
    # too few samples for the carrier: the answer is wrong, which is why attach limits the interval
    coarse = ports.sampled_average_transform(v[:, ::600], t[::600], dt, freqs)     # 8.3 GHz sampling
    full = ports.transform(ports.half_step_average(v), t[:-1] + 0.5 * dt, freqs)
    assert np.max(np.abs(coarse - full)) > 0.1 * np.max(np.abs(full))


def test_s_matrix_of_two_ports_on_a_line():
    """Two ports a distance d apart on a line of impedance Z0, both of resistance R. Each port
    sees Z0 one way and, the other way, a line of length d ending in R parallel Z0."""
    z0, r = 100.0, 50.0
    n, j1, j2 = 500, 200, 320
    dy = 1e-4
    freqs = np.linspace(3.5e9, 6.5e9, 7)
    t, v, th, vs, _ = _line_run(r, z0, loads=[(j2, r)], n=n, jp=j1, steps=9000)
    col, _, _ = _s_from_run(t, v, th, vs, [r, r], freqs)
    beta = 2 * np.pi * freqs / C0
    d = (j2 - j1) * dy
    zl = 1.0 / (1.0 / r + 1.0 / z0)                         # port 2 resistor parallel far line
    gam = (zl - z0) / (zl + z0)
    z_far = z0 * (1 + gam * np.exp(-2j * beta * d)) / (1 - gam * np.exp(-2j * beta * d))
    z_seen = 1.0 / (1.0 / z0 + 1.0 / z_far)                 # other half of the line in parallel
    s11 = (z_seen - r) / (z_seen + r)
    np.testing.assert_allclose(col[0], s11, atol=5e-8)
    # voltage at port 2: the wave that leaves port 1 towards it, plus its reflection there
    v1 = (1 + s11) / 2                                      # V1 / Vs
    v2 = v1 * (1 + gam) * np.exp(-1j * beta * d) / (1 + gam * np.exp(-2j * beta * d))
    np.testing.assert_allclose(col[1], 2 * v2, atol=5e-8)   # equal impedances: S21 = 2 V2 / Vs
    # passivity: nothing is created
    assert np.all(np.abs(col[0]) ** 2 + np.abs(col[1]) ** 2 < 1.0)


def test_shorted_stub_gives_the_textbook_reactance():
    """A short a distance d from the port, matched line on the other side:
    Z = Z0 parallel j Z0 tan(beta d). Checks the sign convention too: just below a quarter wave the
    stub is inductive, so the imaginary part of the impedance is positive."""
    z0, r, jp, js = 100.0, 50.0, 200, 260
    freqs = np.linspace(3.5e9, 6.5e9, 7)
    t, v, th, vs, _ = _line_run(r, z0, jp=jp, steps=40000, stub=js)
    col, v_bar, vs_hat = _s_from_run(t, v, th, vs, [r], freqs)
    d = (js - jp) * 1e-4
    zs = 1j * z0 * np.tan(2 * np.pi * freqs / C0 * d)
    z = 1.0 / (1.0 / z0 + 1.0 / zs)
    np.testing.assert_allclose(ports.input_impedance(v_bar[0], vs_hat, r), z, rtol=2e-6)
    np.testing.assert_allclose(col[0], (z - r) / (z + r), atol=2e-6)
    assert np.all(np.imag(z[np.tan(2 * np.pi * freqs / C0 * d) > 0]) > 0)


def test_z_from_s_round_trip():
    rng = np.random.default_rng(3)
    r = np.array([50.0, 75.0, 30.0])
    z = rng.normal(size=(4, 3, 3)) * 40 + 1j * rng.normal(size=(4, 3, 3)) * 40 + 80 * np.eye(3)
    sr = np.sqrt(r)
    zn = z / sr[None, :, None] / sr[None, None, :]
    s = (zn - np.eye(3)) @ np.linalg.inv(zn + np.eye(3))
    np.testing.assert_allclose(ports.z_from_s(s, r), z, rtol=1e-10)


# ---------------------------------------------------------------------------------------------
# The Tidy3D side: attaching ports to a simulation and building the scene (CPU only)
# ---------------------------------------------------------------------------------------------

def _plate_sim(td, nx=4, ny=60, nz=4, dl=250.0):
    """Two PEC plates (the z boundaries) with periodic x: an ideal line along y."""
    return td.Simulation(
        size=(nx * dl, ny * dl, nz * dl),
        grid_spec=td.GridSpec.uniform(dl=dl),
        run_time=2e-9,
        boundary_spec=td.BoundarySpec(
            x=td.Boundary.periodic(), y=td.Boundary.pml(),
            z=td.Boundary(minus=td.PECBoundary(), plus=td.PECBoundary())),
        medium=td.Medium(permittivity=1.0), subpixel=False)


@pytest.mark.parametrize("every", (1, 7))
def test_the_rest_of_a_record(every):
    """Voltages that are sums of decaying exponentials, one of them without ringing: the transform of a record
    and that of its rest give that of a record ten times as long."""
    dt, f = 1e-13, np.r_[1e6, np.linspace(1e8, 2e10, 30)]
    rate = np.r_[-2e10, np.array([-2e10, -6e9, -3e9]) + 2j * np.pi * np.array([5e9, 9e9, 15e9])]
    size = np.array([[1.0, 0.5, 0.3j, 0.2], [0.1, 0.1, 0.6, 0.4 + 0.2j]])
    t = np.arange(0, 210001, every) * dt
    v = np.real(size @ np.exp(rate[:, None] * t))
    whole = ports.sampled_average_transform(v, t, dt, f)
    size = np.abs(whole).max()
    v, t = v[:, :t.size // 10], t[:t.size // 10]
    seen = ports.sampled_average_transform(v, t, dt, f)
    assert np.abs(whole - seen).max() > 1e-3 * size
    rate, amplitude, _, others = ports.foretold(v, t, dt, f, 0.0, 2e10)
    wrong = np.abs(seen + ports.rest(rate, amplitude, t[-1], dt, f) - whole).max()
    assert wrong < 2 * np.abs(others).max() + 1e-7 * size < 1e-5 * size
    # with a tenth of the signal left there is a fit, but not one to trust
    v, t = v[:, :t.size // 3], t[:t.size // 3]
    rest = ports.rest(*ports.ringing(v, t, 0.0, 2e10), t[-1], dt, f)
    assert np.abs(ports.sampled_average_transform(v, t, dt, f) + rest - whole).max() < 1e-3 * size
    with pytest.raises(ValueError, match="still to come"):
        ports.foretold(v, t, dt, f, 0.0, 2e10)
    with pytest.raises(ValueError, match="too soon after the pulse"):
        ports.ringing(v, t, t[-10], 2e10)


def test_a_record_of_which_only_rounding_is_left():
    """Nothing is added for noise at the end, which a fit would take for a slow decay; and the sum over the
    steps to come is that of the exponentials themselves."""
    dt, t, f = 1e-13, np.arange(6000) * 1e-13, np.array([1e6, 1e9, 1e10])
    v = np.exp(-((t - 5e-11) / 1e-11) ** 2)[None] + 2e-8 * np.random.default_rng(0).standard_normal(t.size)
    rate, amplitude, offset, off = ports.foretold(v, t, dt, f, 1.5e-10, 1e10)
    assert rate.size == 0 and not off.any() and not offset.any()
    assert not ports.rest(rate, amplitude, t[-1], dt, f).any()
    rate, amplitude = np.array([-4e9 + 3e10j, -4e9 - 3e10j]), np.array([[0.5 + 0.1j], [0.5 - 0.1j]])
    n = np.arange(3, 60000)
    there = np.exp(np.outer(n * dt, rate)) @ amplitude
    np.testing.assert_allclose(
        ports.later(rate, amplitude, t[-1], dt, f, 3)[0],
        ports.transform(there[:, 0].real, t[-1] + n * dt, f), rtol=1e-9)


def test_the_sum_of_a_record_is_zero():
    """After a pulse without a part at 0 Hz: the transform of a record at the low end of a band where the
    pulse has a thousandth of its peak, from a record that was cut, one with rounding in it, and one that
    goes on after its end with a discharge far below it."""
    dt, f = 1e-13, np.geomspace(1e7, 2e10, 30)

    def record(rate, size, n=60000):
        """The pulse, and each exponential started by it, with the transform of both continued to the end."""
        t = np.arange(n) * dt
        s = (t - 8e-11) / 1e-11
        pulse = np.where(t < 1.6e-10, -s * np.exp(-0.5 * s ** 2), 0.0)
        rate, size = np.array(rate), np.array(size)
        answer = (np.exp(np.outer(t, rate)) @ size).real * dt
        long = 2 * n
        v = pulse + np.fft.irfft(np.fft.rfft(pulse, long) * np.fft.rfft(answer, long), long)[:n]
        turn = np.exp(2j * np.pi * f * dt)[:, None]
        there = 1 + 0.5 * dt * ((1 / (1 - np.exp(rate * dt) / turn)) @ size
                                + (1 / (1 - np.exp(rate.conj() * dt) / turn)) @ size)
        return t, v, ports.sampled_average_transform(pulse, t, dt, f) * there

    def off(v, n, balanced):
        """How far the transform with its rest is off, over its largest value, and the estimate of that."""
        rate, amplitude, offset, others = ports.foretold(v[:n], t[:n], dt, f, 1.6e-10, 2e10, balanced)
        got = ports.sampled_average_transform(v[:n], t[:n], dt, f) + offset[0]
        got = got + ports.rest(rate, amplitude, t[n - 1], dt, f)[0]
        return np.abs(got - whole) / peak, 2 * np.abs(others).max(axis=(0, 1)) / peak

    rings = [-5e9 + 2.3e10j, -4.5e9 + 7e10j, *(-1e10 * (1 + k) + 1.6e10j * k for k in range(1, 9))]
    size = [3e9, 2e9] + [4e9] * 8
    t, v, whole = record(rings, size)
    peak = np.abs(whole).max()
    assert np.abs(whole[0]) < 2e-3 * peak
    noise = 2e-8 * np.abs(v).max() * np.random.default_rng(0).standard_normal(v.size)
    for n in (5000, 6000):                                              # cut with half a hundredth of it left
        free, held = off(v + noise, n, False)[0], off(v + noise, n, True)[0]
        assert free[0] > 1e-5 and held[0] < 0.02 * free[0] and held.max() < 2e-4
    n = 45000                                                           # and with nothing left
    rounded = v + 3e-7 * peak * np.abs(v) / np.abs(v).sum()
    assert off(rounded, n, False)[0][0] > 2.9e-7 and off(rounded, n, True)[0][0] < 1e-9
    for tau in (5e-8, 5e-7):
        t, v, whole = record([*rings, -1 / tau], [*size, 1 / tau])
        (before, silent), (after, said) = off(v, n, False), off(v, n, True)
        np.testing.assert_allclose(after, before, rtol=1e-9)
        assert not silent.any() and np.all(said[:15] > after[:15]) and said[0] < 3 * after[0]


def test_attach_adds_source_monitors_and_attrs():
    td = pytest.importorskip("tidy3d")
    from openem import rf
    sim = _plate_sim(td)
    p1 = LumpedPort("in", (0, -2500, 0), (1000, 0, 1000), 2, 50)
    p2 = LumpedPort("out", (0, 2500, 0), (1000, 0, 1000), 2, 50)
    st = rf.default_source_time(np.linspace(4e9, 8e9, 5))
    assert st.freq0 == 6e9 and st.fwidth == 2e9
    s1 = rf.attach(sim, [p1, p2], drive="in", source_time=st)
    assert [s.name for s in s1.sources] == [ports.source_name("in")]
    assert {m.name for m in s1.monitors} == {ports.monitor_name("in"), ports.monitor_name("out")}
    assert s1.normalize_index == 0
    got, drive = ports.parse_attrs(s1.attrs)
    assert got == [p1, p2] and drive == "in"
    # survives a round trip through JSON, which is how a simulation is stored
    back = td.Simulation.parse_raw(s1.json())
    assert ports.parse_attrs(back.attrs) == ([p1, p2], "in")
    with pytest.raises(ValueError, match="already carries ports"):
        rf.attach(s1, [p1], drive="in", source_time=st)
    with pytest.raises(ValueError, match="needs a source_time"):
        rf.attach(sim, [p1], drive="in")


def test_scene_gets_resistor_and_source_on_the_port_cells():
    td = pytest.importorskip("tidy3d")
    from openem import rf, scene
    sim = _plate_sim(td)
    p1 = LumpedPort("in", (0, -2500, 0), (1000, 0, 1000), 2, 50)
    p2 = LumpedPort("out", (0, 2500, 0), (1000, 0, 1000), 2, 80)
    st = rf.default_source_time(np.linspace(40e9, 80e9, 5))
    sc = scene.from_simulation(rf.attach(sim, [p1, p2], drive="in", source_time=st))
    assert sc.sigma_ez is not None and sc.sigma_ex is not None
    assert not np.any(sc.sigma_ex) and not np.any(sc.sigma_ey)
    dl = 250e-6
    for port in (p1, p2):
        c = ports.locate(sc.grid, port)
        assert c.n == (4, 1, 4)
        # the whole period wide, the whole gap high: sigma = H / (R W dy)
        want = 1000e-6 / (port.impedance * 1000e-6 * dl)
        np.testing.assert_allclose(sc.sigma_ez[c.slices], want, rtol=1e-12)
    assert np.count_nonzero(sc.sigma_ez) == 2 * 16
    assert len(sc.dipoles) == 1
    d = sc.dipoles[0]
    c = ports.locate(sc.grid, p1)
    assert d.component == 2 and not d.magnetic
    np.testing.assert_array_equal(d.indices, c.indices())
    np.testing.assert_allclose(d.coef, 1.0 / (50.0 * 1000e-6 * dl), rtol=1e-12)
    assert {m.name for m in sc.field_time_monitors} == {ports.monitor_name("in"),
                                                         ports.monitor_name("out")}


def test_attach_several_driven_ports():
    td = pytest.importorskip("tidy3d")
    from openem import rf, scene
    sim = _plate_sim(td)
    p1 = LumpedPort("in", (0, -2500, 0), (1000, 0, 1000), 2, 50)
    p2 = LumpedPort("mid", (0, 0, 0), (1000, 0, 1000), 2, 60)
    p3 = LumpedPort("out", (0, 2500, 0), (1000, 0, 1000), 2, 80)
    st = rf.default_source_time(np.linspace(40e9, 80e9, 5), td)
    delay = 3e-12
    both = rf.attach(sim, [p1, p2, p3], drive=["out", "in"], source_time=st, delays={"out": delay})
    # the sources come in the order of the ports, whatever the order they were named in
    assert [s.name for s in both.sources] == [ports.source_name("in"), ports.source_name("out")]
    assert both.sources[0].source_time == st
    late = both.sources[1].source_time
    assert late.offset == pytest.approx(st.offset + 2 * np.pi * st.fwidth * delay, rel=1e-12)
    assert late.phase == pytest.approx(st.phase + 2 * np.pi * st.freq0 * delay, rel=1e-12)
    t = np.linspace(0, 1e-10, 2001)
    np.testing.assert_allclose(np.real(late.amp_time(t + delay)), np.real(st.amp_time(t)),
                               atol=1e-9)
    got, drive = ports.parse_attrs(both.attrs)
    assert got == [p1, p2, p3] and drive == ("in", "out")
    back = td.Simulation.parse_raw(both.json())
    assert ports.parse_attrs(back.attrs) == ([p1, p2, p3], ("in", "out"))
    # one name in a list is the single driven port it always was
    assert rf.attach(sim, [p1, p2], drive=["in"], source_time=st) == \
        rf.attach(sim, [p1, p2], drive="in", source_time=st)
    assert rf.attach(sim, [p1, p2], drive=[]) == rf.attach(sim, [p1, p2])
    # the scene: a resistor at every port, a current source at each of the two driven ones
    sc = scene.from_simulation(both)
    assert len(sc.dipoles) == 2
    for d, port in zip(sc.dipoles, (p1, p3)):
        np.testing.assert_array_equal(d.indices, ports.locate(sc.grid, port).indices())
        np.testing.assert_allclose(d.coef, 1.0 / (port.impedance * 1000e-6 * 250e-6), rtol=1e-12)
    assert np.count_nonzero(sc.sigma_ez) == 3 * 16
    with pytest.raises(ValueError, match="is not among the ports"):
        rf.attach(sim, [p1, p2], drive=["in", "zz"], source_time=st)
    with pytest.raises(ValueError, match="driven once"):
        rf.attach(sim, [p1, p2], drive=["in", "in"], source_time=st)
    with pytest.raises(ValueError, match="not driven"):
        rf.attach(sim, [p1, p2], drive="in", source_time=st, delays={"mid": delay})
    with pytest.raises(ValueError, match="has to be positive"):
        rf.attach(sim, [p1, p2], drive=["in", "mid"], source_time=st, delays={"mid": -delay})


def test_scene_refuses_inconsistent_port_simulations():
    td = pytest.importorskip("tidy3d")
    from openem import rf, scene
    sim = _plate_sim(td)
    p1 = LumpedPort("in", (0, -2500, 0), (1000, 0, 1000), 2, 50)
    st = rf.default_source_time(np.linspace(40e9, 80e9, 5))
    good = rf.attach(sim, [p1], drive="in", source_time=st)
    stripped = good.updated_copy(attrs={})
    with pytest.raises(ValueError, match="no ports under sim.attrs"):
        scene.from_simulation(stripped)
    spec = dict(good.attrs["openem"])
    spec["drive"] = None
    with pytest.raises(ValueError, match="do not match the driven port"):
        scene.from_simulation(good.updated_copy(attrs={"openem": spec}))


def test_ports_and_symmetry():
    """A port that is its own mirror image is one like any other, for the whole domain is solved."""
    td = pytest.importorskip("tidy3d")
    from openem import rf, scene
    sim = _plate_sim(td)
    st = rf.default_source_time(np.linspace(40e9, 80e9, 5))

    def built(symmetry, x=0):
        port = LumpedPort("in", (x, -2500, 0), (500, 0, 1000), 2, 50)
        return scene.from_simulation(
            rf.attach(sim.updated_copy(symmetry=symmetry), [port], drive="in", source_time=st))

    with_it, without = built((1, 0, 0)), built((0, 0, 0))
    np.testing.assert_array_equal(with_it.sigma_ez, without.sigma_ez)
    np.testing.assert_array_equal(with_it.dipoles[0].coef, without.dipoles[0].coef)
    with pytest.raises(ValueError, match="makes zero"):
        built((-1, 0, 0))
    with pytest.raises(NotImplementedError, match="beside the symmetry plane"):
        built((1, 0, 0), x=250)


def test_port_voltage_is_read_from_the_port_cells():
    """The CPU side of the read-out, end to end: a synthetic solver output in which every cell
    holds its own value goes through the regular time-monitor assembly, and the port voltage has to
    come out as the weighted sum over exactly the port cells."""
    td = pytest.importorskip("tidy3d")
    from openem import rf, scene
    from openem.nb import backend
    sim = _plate_sim(td, nx=8, ny=40, nz=6)
    sheet = LumpedPort("sheet", (-125, -1000, 0), (750, 0, 1500), 2, 50)       # x from -500 to 250
    wire = LumpedPort("wire", (500, 1500, -250), (0, 0, 500), 2, 75)           # two cells of the gap
    st = rf.default_source_time(np.linspace(40e9, 80e9, 5))
    psim = rf.attach(sim, [sheet, wire], drive="sheet", source_time=st)
    sc = scene.from_simulation(psim)
    rng = np.random.default_rng(11)
    for port in (sheet, wire):
        cells = ports.locate(sc.grid, port)
        spec = {m.name: m for m in sc.field_time_monitors}[ports.monitor_name(port.name)]
        mon = next(m for m in psim.monitors if m.name == ports.monitor_name(port.name))
        assert spec.interval == 1 and spec.step_begin == 0
        # the recorded box has to contain the port cells
        for d in range(3):
            assert spec.origin[d] <= cells.lo[d]
            assert spec.origin[d] + spec.box[d] >= cells.lo[d] + cells.n[d]
        nt = 5
        raw = rng.normal(size=(1, nt) + tuple(spec.box))                      # V/m
        data = backend._fieldtime_data(psim, sc, mon, {f"tim:{mon.name}": raw})
        t, volts = rf._port_voltage({mon.name: data}, sc.grid, port)
        sl = tuple(slice(cells.lo[d] - spec.origin[d], cells.lo[d] - spec.origin[d] + cells.n[d])
                   for d in range(3))
        want = np.array([(cells.voltage_weights() * raw[0, k][sl]).sum() for k in range(nt)])
        np.testing.assert_allclose(volts, want, rtol=1e-9, atol=1e-18)
        np.testing.assert_allclose(t, np.arange(nt) * sc.dt, rtol=1e-12)
        # a run that is not stopped early records this many samples; fewer means it stopped at
        # the shutoff level
        assert rf._nominal_samples(psim, ports.monitor_name(port.name)) == spec.num_slots > nt


def test_collect_turns_a_recorded_run_into_s_parameters():
    """The whole read-out without a GPU. A line simulated here in numpy, with the simulation's own
    time step and the port's own source pulse, gives the port voltage; it is written into a solver
    output, assembled into monitor data the regular way and handed to rf.collect. S11 has to come
    out at (Z0/2 - R) / (Z0/2 + R), which pins the time axis and the half-step alignment of the
    source. A record that stops before run_time is marked as ended by field decay."""
    td = pytest.importorskip("tidy3d")
    from openem import rf, scene
    from openem.nb import backend
    z0, r = 80.0, 50.0
    sim = _plate_sim(td, nx=8, ny=40, nz=6)
    port = LumpedPort("p", (0, 0, 0), (2000, 0, 1500), 2, r)      # the whole cross-section
    freqs = np.linspace(40e9, 80e9, 9)
    psim = rf.attach(sim, [port], drive="p", source_time=rf.default_source_time(freqs))
    sc = scene.from_simulation(psim)
    name = ports.monitor_name("p")
    spec = {m.name: m for m in sc.field_time_monitors}[name]
    mon = next(m for m in psim.monitors if m.name == name)
    src = next(x for x in psim.sources if x.name == ports.source_name("p"))
    nominal = spec.num_slots
    t_half = (np.arange(nominal - 1) + 0.5) * sc.dt
    vs = np.real(np.asarray(src.source_time.amp_time(t_half)))
    volts = _line_run(r, z0, n=40, jp=20, dy=C0 * sc.dt, vs=vs)[1][0]          # (nominal,)
    per_volt = 1.0 / ports.locate(sc.grid, port).voltage_weights().sum()       # uniform field
    raw = np.zeros((1, nominal) + tuple(spec.box))                             # V/m
    raw[0] = (volts * per_volt)[:, None, None, None]
    want = (z0 / 2 - r) / (z0 / 2 + r)

    def collected(nt):
        data = backend._fieldtime_data(psim, sc, mon, {f"tim:{name}": raw[:, :nt]})
        return rf.collect([port], freqs, {"p": td.SimulationData(simulation=psim, data=[data])})

    full = collected(nominal)
    np.testing.assert_allclose(full.s[:, 0, 0], want, atol=1e-8)
    np.testing.assert_allclose(full.z_in("p"), z0 / 2, rtol=1e-7)
    # at the magic time step the numpy line keeps a residue of a few 1e-6 that changes sign every
    # step (the pulse starts with a small jump, and no resistor damps that); nothing else is left
    assert full.decayed == {"p": False} and full.tail["p"] < 1e-4
    assert full.truncation["p"] < 1e-4
    early = collected(nominal // 2)                 # the pulse is long over, nothing is lost
    np.testing.assert_allclose(early.s[:, 0, 0], want, atol=1e-8)
    assert early.decayed == {"p": True} and early.truncation["p"] < 1e-4
    assert rf.truncation_note(early.truncation["p"], True) is None
    cut = collected(int(src.source_time.offset / (2 * np.pi * src.source_time.fwidth) / sc.dt))
    assert cut.truncation["p"] > 0.1                # stopped at the peak of the pulse
    assert "Increase run_time" in rf.truncation_note(cut.truncation["p"], False)


def test_a_run_that_diverged_is_an_error_and_not_a_set_of_zeros():
    import openem.em as em
    from openem.nb import backend

    error = backend.DivergenceError("the energy grew")
    error.sim = em.Simulation(size=(1, 1, 1), run_time=1e-13, grid_spec=em.GridSpec.uniform(dl=0.1))
    error.ours = {"mon:flux": np.ones(3)}
    with pytest.raises(backend.DivergenceError, match="grew"):
        backend.failed_data(error, "run")


def test_an_amplitude_where_the_pulse_is_weak_is_no_divergence():
    """10 at a frequency where the pulse has a thousandth of its peak is a slow discharge, and 10 where it is
    strong is not possible."""
    import xarray as xr

    import openem.em as em
    from openem.nb import backend

    pulse = em.GaussianPulse(freq0=5e9, fwidth=1e9)
    weak = 5e9 - 1e9 * np.sqrt(2 * np.log(1e3))
    source = em.ModeSource(size=(1, 1, 0), source_time=pulse, direction="+")
    for size, most in (([[10.0, 1.0]], 1.0), ([[1.0, 10.0]], 100.0), ([[10.0, 10.0]], 100.0)):
        amps = xr.DataArray(np.array(size), dims=("direction", "f"), coords={"f": [weak, 5e9]})
        assert backend._amp2(amps, amps.values, [source], 10.0) == pytest.approx(most, rel=1e-6)
    lost = xr.DataArray(np.array([[2e3, 1.0]]), dims=("direction", "f"), coords={"f": [weak, 5e9]})
    assert backend._amp2(lost, lost.values, [source], 10.0) > 10.0


def _tank_run(q_loaded, periods, f0=5e9, fw=1.5e9, r=50.0, per_period=200):
    """A lossless LC tank across a port, stepped with the solver's semi-implicit scheme: the port
    resistor is its only load, so the ringing decays with the loaded Q."""
    w0 = 2 * np.pi * f0
    z_char = r / q_loaded
    ind, cap = z_char / w0, 1.0 / (z_char * w0)
    dt = 1.0 / (f0 * per_period)
    n = int(periods * per_period)
    t_half = (np.arange(n) + 0.5) * dt
    tau = 1.0 / (2 * np.pi * fw)
    vs = np.exp(-((t_half - 5 * tau) ** 2) / (2 * tau ** 2)) * np.cos(w0 * t_half)
    v = np.zeros(n + 1)
    cur = 0.0
    for k in range(n):
        cur += dt / ind * v[k]
        v[k + 1] = ((cap / dt - 0.5 / r) * v[k] + vs[k] / r - cur) / (cap / dt + 0.5 / r)
    return v, t_half, vs, dt


def test_truncation_error_tracks_what_ending_early_costs():
    """Cut a long record of a ringing tank short and compare the S11 from the short record with
    the one from the whole record: the estimate made from the short record alone has to be of
    the size of that difference, from a badly truncated run to a well decayed one."""
    q_loaded, f0, r = 25.0, 5e9, 50.0
    v, t_half, vs, dt = _tank_run(q_loaded, periods=300)
    freqs = np.linspace(0.8 * f0, 1.2 * f0, 201)
    step = ports.half_step_average(v)[None, :]

    def s11(n):
        vs_hat = ports.transform(vs[:n], t_half[:n], freqs)
        col = ports.s_column(ports.transform(step[:, :n], t_half[:n], freqs), vs_hat,
                             np.array([r]), 0)
        return col[0], vs_hat

    truth, _ = s11(t_half.size)
    tau_amp = q_loaded / (np.pi * f0)                    # decay time of the amplitude
    t_src = 10.0 / (2 * np.pi * 1.5e9)                   # the source pulse is over
    for left in (1e-1, 1e-2, 1e-3):
        n = int((t_src + tau_amp * np.log(1.0 / left)) / dt)
        short, vs_hat = s11(n)
        actual = float(np.max(np.abs(short - truth)))
        est = ports.truncation_error(step[:, :n], t_half[:n], vs_hat, freqs, np.array([r]), 0, t_src)
        assert est == pytest.approx(actual, rel=0.02), (left, actual, est)
        assert 0.5 * left < actual < 3.0 * left          # about what is left of the ringing
    # a record that holds nothing at the end costs nothing
    quiet = np.concatenate([step[0, :2000], np.zeros(4000)])[None, :]
    th = (np.arange(6000) + 0.5) * dt
    vs_long = np.concatenate([vs[:2000], np.zeros(4000)])
    assert ports.truncation_error(quiet, th, ports.transform(vs_long, th, freqs), freqs,
                                  np.array([r]), 0, 2000 * dt) == 0.0


def test_truncation_error_holds_when_several_resonances_ring_at_once():
    """Resonances that decay together beat against each other, so what one stretch of the record adds at one
    frequency goes up and down from stretch to stretch. The fit sees all of them, and its estimate is the
    error wherever the record is cut. That from the stretches at the end, for a record that ends too soon
    after the pulse, stays within a factor of three of it."""
    dt, tau = 1e-12, 1.2e-9
    t = (np.arange(40000) + 0.5) * dt
    rec = np.exp(-t / tau) * (np.cos(2 * np.pi * 7.1e9 * t) + 0.8 * np.cos(2 * np.pi * 9.4e9 * t + 1.0)
                              + 0.5 * np.cos(2 * np.pi * 12.3e9 * t + 2.0))
    freqs = np.linspace(5e9, 15e9, 201)
    one = np.ones(freqs.size)
    ratios = {0.0: [], 1.0: []}                                       # the pulse is over at once, or never
    for n in range(3000, 12001, 250):
        actual = 2.0 * float(np.max(np.abs(ports.transform(rec[n:], t[n:], freqs))))
        for after, found in ratios.items():
            est = ports.truncation_error(rec[None, :n], t[:n], one, freqs, np.array([50.0]), 0, after)
            found.append(est / actual)
    assert ratios[0.0] == pytest.approx(np.ones(len(ratios[0.0])), rel=0.01)
    assert 1 / 3 < min(ratios[1.0]) and max(ratios[1.0]) < 3.0, ratios[1.0]
    # a record that is not decaying gets the cap, however it is cut
    steady = np.cos(2 * np.pi * 7.1e9 * t[:8000])[None, :]
    last = 2.0 * float(np.max(np.abs(ports.transform(steady[:, 7200:], t[7200:8000], freqs))))
    assert ports.truncation_error(steady, t[:8000], one, freqs, np.array([50.0]), 0, 1.0) \
        == pytest.approx(last * ports.Q_CAP / (1 - ports.Q_CAP), rel=1e-6)
    # and no less than a tenth of that from the fit, in both precisions, also where a loud start covers it
    least = 0.1 * last * ports.Q_CAP / (1 - ports.Q_CAP)
    loud = steady * (1 + 50 * np.exp(-t[:8000] / 5e-10))
    for rec in (steady, steady.astype(np.float32), loud.astype(np.float32)):
        assert ports.truncation_error(rec, t[:8000], one, freqs, np.array([50.0]), 0, 0.0) > least


def test_truncation_error_of_a_pulse_that_goes_back_and_forth():
    """On a short line between ports that match it almost, the record is a row of pulses, each a small part
    of the one before. What the stretches at its end show depends on whether the run stopped between two
    pulses or within one, and the estimate from them can be a hundred times too large or too small. The fit
    is right wherever it stops, once two pulses have followed the one of the source."""
    dt, apart, each = 1e-12, 1.0e-9, 0.12
    t = (np.arange(20000) + 0.5) * dt
    shape = lambda s: np.exp(-(s / 1.1e-10) ** 2 / 2) * np.cos(2 * np.pi * 5e9 * s)
    rec = sum(each ** k * shape(t - 0.6e-9 - k * apart) for k in range(18))[None, :]
    freqs = np.linspace(3e9, 7e9, 81)
    source = ports.transform(shape(t - 0.6e-9), t, freqs)
    fitted, cut = [], []
    for n in range(3300, 6300, 100):
        actual = 2.0 * np.max(np.abs(ports.transform(rec[:, n:], t[n:], freqs) / source))
        for after, found in ((1.2e-9, fitted), (1.0, cut)):
            said = ports.truncation_error(rec[:, :n], t[:n], source, freqs, np.array([50.0]), 0, after)
            found.append(said / actual)
    print("fitted", min(fitted), max(fitted), "from the end", min(cut), max(cut))
    assert 0.5 < min(fitted) and max(fitted) < 2.0
    assert max(cut) > 10.0


def test_the_note_on_ending_early_depends_on_what_ended_the_run():
    """Below a hundredth nothing is said: a run that stops at the default shutoff is there by
    design. Above it, the advice names the setting that ended the run; telling someone to run
    longer when the shutoff level stopped the run would change nothing."""
    from openem import rf
    assert rf.truncation_note(5e-3, decayed=True) is None
    assert rf.truncation_note(5e-3, decayed=False) is None
    assert "Lower shutoff" in rf.truncation_note(3e-2, decayed=True)
    assert "Increase run_time" in rf.truncation_note(3e-2, decayed=False)
    assert rf.truncation_note(float("nan"), decayed=False) is None
    assert "0.03 at 6.6 GHz. Increase" in rf.truncation_note(3e-2, False, where=(6.6e9, 6.6e9))
    assert "0.03 between 6.6 and 6.65 GHz. Lower" in rf.truncation_note(3e-2, True, where=(6.6e9, 6.65e9))


# --- the resistor of a port in an uneven gap --------------------------------------------------------------

def _gap(impedance: float):
    """A port in the gap of 12 mm between the ends of two strips, in a closed box without any loss."""
    from openem import spec

    strip = {"shape": "box", "size": [4, 4, 0], "material": "pec"}
    return spec.build({
        "title": "a gap", "unit": "mm", "frequency": {"min": 1, "max": 2, "points": 5, "unit": "GHz"},
        "objects": [{**strip, "name": "low", "center": [0, -8, 0]},
                    {**strip, "name": "high", "center": [0, 8, 0]}],
        "ports": [{"name": "p", "center": [0, 0, 0], "size": [4, 12, 0], "voltage_axis": "y",
                   "impedance": impedance}],
        "domain": {"center": [0, 0, 0], "size": [22, 26, 22]}, "boundaries": {a: "pec" for a in "xyz"},
        "mesh": {"cells_per_wavelength": 100}, "run": {"time": 3e-9, "shutoff": 1e-9}})


@pytest.mark.parametrize("resistance", [300.0, 1000.0])
def test_a_resistor_takes_more_in_an_uneven_gap(resistance, monkeypatch, tmp_path):
    from openem import rf

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.chdir(tmp_path)
    built = _gap(resistance)
    data = rf.solve(built.sim, built.ports, built.freqs, verbose=False)
    more = resistance * np.real(1 / data.z_in("p"))     # without a loss in the box, all of it is the port's
    about = ports.uneven_loss(4e-3, 1.0, resistance, built.freqs)
    assert np.all((more > about) & (more < 2.5 * about))


def test_a_port_says_when_its_resistor_hides_a_high_impedance():
    from types import SimpleNamespace

    from openem import rf

    def note(resistance, z, name="p"):
        built = _gap(resistance)
        one = np.ones((1, built.freqs.size), dtype=complex)
        return rf.uneven_gap_note(rf.PortData(
            ports=built.ports, freqs=built.freqs, s=np.zeros((built.freqs.size, 1, 1), dtype=complex),
            v={"p": one * z}, i={"p": one}, sim_data={"p": SimpleNamespace(simulation=built.sim)}), name)

    assert note(50.0, 50.0) is None and note(50.0, 5e3) is None     # an ordinary port, and what it reads well
    assert "Give the port" in note(50.0, 2e5)
    assert "Give the port" in note(1000.0, 5e3)
    assert note(1000.0, 50.0) is None                               # a low impedance does not suffer


@pytest.mark.parametrize("resistance, read, told", [(300, 483, False), (1000, 442, True), (3000, 358, True),
                                                    (1e4, 252, True)])
def test_what_a_coil_read_through_ports_of_several_resistances(resistance, read, told):
    """Of 504 kohm at 173.1 MHz, through a port 5 mm wide."""
    from openem import rf

    more = ports.uneven_loss(5e-3, 1.0, resistance, 173.1e6)
    part = more * 504e3 / resistance
    assert abs(504 / (1 + part) / read - 1) < 0.2
    assert (part > rf.UNEVEN_NOTE) == told
