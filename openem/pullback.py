# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""From the derivative of an objective with respect to what the monitors return, to its derivative
with respect to the field samples of the grid (:mod:`openem.gradient`).

Every number a monitor returns is made from the phasors of E and H at their places on the Yee
grid: a field monitor interpolates between them, a mode monitor sums them with the profile of the
mode, a diffraction monitor sums them over the period, a flux is a quadratic form of them. The
functions here run these steps backwards: they are the transposes of the read-outs in
:mod:`openem.nb.backend`, :mod:`openem.scene.guided` and :mod:`openem.flux`, not
discretizations of their own.

A derivative with respect to a complex number ``z`` is kept as ``dJ/dRe z + i dJ/dIm z`` and called
its slope: a change ``dz`` changes the objective by ``Re(conj(slope) dz)``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from openem import colocate, flux
from openem.cpml import C_0, EPSILON_0
from openem.grid import YEE_ON_EDGE, transverse_axes
from openem.ports import locate
from openem.units import UM

E_NAMES = ("Ex", "Ey", "Ez")
H_NAMES = ("Hx", "Hy", "Hz")
D_NAMES = ("Dx", "Dy", "Dz")

#: Start of the names of the monitors that record the fields around a plane.
NEAR = "openem fields near "

#: How far a flux or an amplitude that is made here from the recorded fields may be off from the
#: one the monitor returned, relative to the largest.
SAME = 1e-3


class Slope(NamedTuple):
    """The slopes with respect to the samples of one component on a block of cells: ``values`` is
    ``(nx, ny, nz, nf)`` over the frequencies ``freqs``, ``start`` the first cell of the block."""

    name: str
    start: tuple
    freqs: np.ndarray
    values: np.ndarray


def frequencies(monitor) -> np.ndarray:
    return np.atleast_1d(np.asarray(monitor.freqs, dtype=np.float64))


def places(grid, name: str) -> list:
    """The positions of all samples of a component along x, y and z, in metres."""
    return [(a.edges[:-1] if YEE_ON_EDGE[name][d] else a.centers) for d, a in enumerate(grid.axes)]


# -------------------------------------------------------------------------- what is recorded


def cells_monitor(grid, cells, freqs, fields, name: str):
    """A monitor that records field components at their own places on a block of cells."""
    from openem import em

    lo = [grid.axes[a].edges[cells[a][0]] / UM for a in range(3)]
    hi = [grid.axes[a].edges[cells[a][1]] / UM for a in range(3)]
    return em.FieldMonitor(center=tuple((p + q) / 2 for p, q in zip(lo, hi)),
                           size=tuple(q - p for p, q in zip(lo, hi)), freqs=tuple(freqs),
                           fields=tuple(fields), colocate=False, name=name)


def cells_field(item, grid, cells) -> dict:
    """What such a monitor recorded, ``{name: (nx, ny, nz, nf)}`` on exactly these cells."""
    out = {}
    for name in item.monitor.fields:
        array, take = getattr(item, name), []
        for a, letter in enumerate("xyz"):
            want = places(grid, name)[a][slice(*cells[a])]
            have = np.asarray(array[letter].values, dtype=np.float64) * UM
            if grid.axes[a].n == 1:
                take.append(np.zeros(1, dtype=int))
                continue
            i = np.abs(have[None, :] - want[:, None]).argmin(axis=1)
            if np.any(np.abs(have[i] - want) > 1e-3 * float(np.min(grid.axes[a].dl))):
                raise RuntimeError(f"the samples of {name} along {letter} were not recorded at "
                                   "their places")
            take.append(i)
        out[name] = np.asarray(array.values)[np.ix_(*take, range(array.sizes["f"]))]
    return out


def with_margin(grid, cells, more: int = 1) -> tuple:
    """The block of cells with ``more`` on every side, as far as the grid goes; the whole of a
    periodic axis when it reaches one of its ends."""
    out = []
    for x, (lo, hi) in zip(grid.axes, cells):
        whole = x.is_periodic and (lo < more or hi > x.n - more)
        out.append((0, x.n) if whole else (max(lo - more, 0), min(hi + more, x.n)))
    return tuple(out)


def cells_of_sources(sim, grid) -> list:
    """The block of cells that each source reaches into."""
    out = []
    for source in sim.sources:
        low, high = source.bounds
        block = []
        for x, a, b in zip(grid.axes, low, high):
            first = int(np.searchsorted(x.edges, a * UM, side="right")) - 1
            last = int(np.searchsorted(x.edges, b * UM, side="left"))
            block.append((min(max(first, 0), x.n - 1), min(max(last, first + 1, 1), x.n)))
        out.append(tuple(block))
    return out


def displacement(sim, grid, item, cells, f: int, sizes: dict, speed: float) -> dict:
    """``(a, b)``: the component ``b`` of D over eps0 (V/um) at the samples of the component ``a`` in
    the ``cells``, for the frequency with the index ``f`` of the monitor ``item``: the curl of H, and
    off the diagonal the mean of the four around, as the update of a cell with a permittivity tensor
    takes them. ``sizes`` are those of :func:`openem.gradient._volumes`, ``speed`` is the factor of
    the derivative in time."""
    from openem.scene import boundaries

    phase, block = boundaries.bloch_vector(sim), with_margin(grid, cells, 2)
    h = {name: v[..., f] for name, v in cells_field(item, grid, block).items()}

    def beside(v, axis: int, way: int):
        """The next sample along the axis (``way`` 1) or the one before (-1)."""
        out, x = np.roll(v, -way, axis), grid.axes[axis]
        over = [slice(None)] * 3
        over[axis] = -1 if way == 1 else 0
        whole = x.is_periodic and block[axis] == (0, x.n)
        out[tuple(over)] *= np.exp(2j * np.pi * way * phase[axis]) if whole else 0.0
        return out

    cut = tuple(slice(lo - first, hi - first) for (lo, hi), (first, _) in zip(cells, block))
    out = {}
    for b, name in enumerate(D_NAMES):
        curl = 0.0
        for along, of, sign in (((b + 1) % 3, (b + 2) % 3, 1.0), ((b + 2) % 3, (b + 1) % 3, -1.0)):
            # E of this component lies on the grid lines across, where H changes by one sample
            shape = [1, 1, 1]
            shape[along] = -1
            wide = sizes[E_NAMES[b]][along][slice(*block[along])].reshape(shape) / UM
            curl = curl + sign * (h[H_NAMES[of]] - beside(h[H_NAMES[of]], along, -1)) / wide
        d = curl / (-1j * speed * EPSILON_0 * UM)
        for a, at in enumerate(D_NAMES):
            both = d if a == b else 0.5 * (d + beside(d, a, 1))
            out[at, name] = (both if a == b else 0.5 * (both + beside(both, b, -1)))[cut]
    return out


def planes(sim, grid, monitor) -> list:
    """The planes that a flux or a diffraction monitor is made of, as the scene describes them
    (:class:`openem.model.FluxMonitor`)."""
    from openem.scene import monitors
    from openem.scene.kinds import name_of

    if name_of(monitor) == "DiffractionMonitor":
        return [monitors.flux_monitor(sim, monitors._diffraction_as_flux(monitor), grid)]
    if all(monitor.size):
        return monitors._box_flux(sim, monitor, grid)[0]
    return [monitors.flux_monitor(sim, monitor, grid)]


def around(grid, plane) -> tuple:
    """The cells whose samples a plane needs: one to either side of it, and those it covers."""
    if not 0 < plane.plane_index < grid.axes[plane.axis].n:
        raise NotImplementedError(
            f"the gradient of monitor {plane.name}, which lies on an end of the domain: move it inwards "
            "by one cell")
    cells = [None] * 3
    cells[plane.axis] = (plane.plane_index - 1, plane.plane_index + 1)
    for t, (lo, hi) in zip(transverse_axes(plane.axis), plane.t_bounds):
        x = grid.axes[t]
        first = int(np.searchsorted(x.edges, lo)) - 2
        last = int(np.searchsorted(x.edges, hi)) + 2
        cells[t] = (max(first, 0), min(last, x.n))
        if x.is_periodic:                    # the cell below the first one is the last one
            cells[t] = (0, x.n)
    return tuple(cells)


def extra_monitors(sim, grid) -> list:
    """The monitors that a run needs besides its own for :func:`slopes`: around every plane whose
    data are not linear in the fields, or do not hold them."""
    from openem.scene.kinds import name_of

    return [cells_monitor(grid, around(grid, p), p.freqs, (*E_NAMES, *H_NAMES), NEAR + p.name)
            for m in sim.monitors if name_of(m) in ("FluxMonitor", "DiffractionMonitor")
            for p in planes(sim, grid, m)]


def _tangential(data, grid, plane) -> np.ndarray:
    """The four phasors of a plane as the solver takes them, ``(4, nf, n1, n2)``: the tangential
    E on it and the mean of the tangential H on either side."""
    cells = around(grid, plane)
    near = cells_field(data[NEAR + plane.name], grid, cells)
    t1, t2 = transverse_axes(plane.axis)
    out = np.zeros((4, len(plane.freqs), grid.axes[t1].n, grid.axes[t2].n), dtype=np.complex128)
    window = (slice(None), slice(*cells[t1]), slice(*cells[t2]))
    for q, name in enumerate(("E" + "xyz"[t1], "E" + "xyz"[t2], "H" + "xyz"[t1], "H" + "xyz"[t2])):
        two = np.moveaxis(near[name], plane.axis, 0)                    # (2, n1, n2, nf)
        out[q][window] = np.moveaxis(two[1] if q < 2 else 0.5 * (two[0] + two[1]), -1, 0)
    return out


def _from_tangential(grid, plane, slopes: np.ndarray) -> list[Slope]:
    """:func:`_tangential` backwards."""
    cells = around(grid, plane)
    t1, t2 = transverse_axes(plane.axis)
    window = (slice(None), slice(*cells[t1]), slice(*cells[t2]))
    out = []
    for q, name in enumerate(("E" + "xyz"[t1], "E" + "xyz"[t2], "H" + "xyz"[t1], "H" + "xyz"[t2])):
        one = np.moveaxis(slopes[q][window], 0, -1)
        both = np.stack([np.zeros_like(one), one] if q < 2 else [0.5 * one, 0.5 * one])
        out.append(Slope(name, tuple(c[0] for c in cells), np.asarray(plane.freqs, dtype=float),
                         np.moveaxis(both, 0, plane.axis)))
    return out


# ------------------------------------------------------------------------------ the read-outs


def _agree(made: np.ndarray, returned: np.ndarray, name: str) -> float:
    """The real factor between what is made here and what the monitor returned: a plane wave
    counts per area of its own monitor. They have to agree apart from it."""
    size = float(np.sum(np.abs(made) ** 2))
    if size == 0.0:
        return 1.0
    factor = float(np.sum(np.conj(made) * returned).real) / size
    off = float(np.abs(factor * made - returned).max() / np.abs(returned).max())
    if off > SAME or factor <= 0:
        raise NotImplementedError(
            f"the data of monitor {name!r} do not follow from the fields around it (off by "
            f"{off:.1e}): there is no gradient for an objective of it")
    return factor


def of_flux(sim, grid, data, item, slope: np.ndarray) -> list[Slope]:
    """``slope`` belongs to ``FluxData.flux``, one real number per frequency."""
    monitor, planes_ = item.monitor, planes(sim, grid, item.monitor)
    made, parts = np.zeros(len(slope)), []
    for plane in planes_:
        phasors = _tangential(data, grid, plane)
        to_points, dS1, dS2 = flux.flux_form(grid, plane)
        way = float(plane.normal_dir) / UM ** 2
        at = [to_points[q][0] @ phasors[q] @ to_points[q][1].T for q in range(4)]
        areas = (dS1 * way, dS2 * way)
        made += 0.5 * np.sum(at[0] * np.conj(at[3]) * areas[0] - at[1] * np.conj(at[2]) * areas[1],
                             axis=(1, 2)).real
        back = (0.5 * areas[0] * at[3], -0.5 * areas[1] * at[2], -0.5 * areas[1] * at[1],
                0.5 * areas[0] * at[0])
        parts.append(np.stack([to_points[q][0].T @ back[q] @ to_points[q][1] for q in range(4)]))
    factor = _agree(made, np.asarray(item.flux.values), monitor.name)
    weight = (factor * np.real(slope))[None, :, None, None]
    return [s for plane, part in zip(planes_, parts) for s in _from_tangential(grid, plane, weight * part)]


def _to_target(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The matrix with which :func:`openem.colocate.interp_to` goes from the samples to the target
    positions along one axis, ``(targets, samples)``."""
    target = np.clip(target, source.min(), source.max())
    return colocate._lerp_axis(np.eye(source.size), source, target, 0)


def _across_periods(sim, grid, origin, source: list, target: list) -> list:
    """The matrices ``(targets, samples)`` along the three axes from the samples of a component to
    the points where it is returned, with the neighbouring periods at the ends of a periodic axis
    as :func:`openem.colocate.with_neighbours` adds them; complex where a period has a phase."""
    from openem.scene import boundaries

    scene = SimpleNamespace(grid=grid, bloch_k=boundaries.bloch_vector(sim))
    ways = []
    for d, (own, to) in enumerate(zip(source, target)):
        def along(x, rest):
            return [x if a == d else rest[a][:1] for a in range(3)]

        # each sample in turn alone, along the first dimension
        alone = np.eye(own.size).reshape(own.size, *(own.size if a == d else 1 for a in range(3)))
        wider, at = colocate.with_neighbours(scene, alone, along(own, source), origin, along(to, source))
        ways.append(_to_target(at[d], to) @ wider.reshape(own.size, -1).T)
    return ways


def of_field(sim, grid, item, name: str, slope: np.ndarray) -> list[Slope]:
    """``slope`` belongs to one component of ``FieldData``, over ``(x, y, z, f)``."""
    from openem.scene import monitors

    start, box = monitors.stored_box(item.monitor, grid, monitors.field_bytes(item.monitor))
    source = colocate.sample_coords(grid, start, box, name)
    target = [np.asarray(getattr(item, name)[a].values, dtype=np.float64) * UM for a in "xyz"]
    ways = [np.conj(w) for w in _across_periods(sim, grid, start, source, target)]
    return [Slope(name, start, frequencies(item.monitor),
                  np.einsum("abcf,ai,bj,ck->ijkf", slope, *ways, optimize=True))]


def port_monitors(grid, ports, freqs) -> list:
    """The monitors that :func:`of_ports` needs: the field along each port on its cells."""
    out = []
    for port in ports:
        on = locate(grid, port)
        out.append(cells_monitor(grid, [(a, a + n) for a, n in zip(on.lo, on.n)], freqs,
                                 [E_NAMES[on.axis]], NEAR + "port " + port.name))
    return out


def of_ports(grid, data, ports, freqs, pulse, dt: float, v: np.ndarray, slope: np.ndarray
             ) -> list[Slope]:
    """``slope`` belongs to the port voltages ``v`` per volt of the source, over ``(port, f)``.

    A voltage is the sum of ``w E`` over the cells of the port, and its transform is that of the
    means of every two steps (:mod:`openem.ports`), which are ``cos(w dt / 2)`` times the sum with
    the phasors. It has the time dependence ``exp(+j w t)``, that of a phasor conjugated, and
    counts per volt of the ``pulse``, with the amplitude and the phase that a phasor keeps."""
    unit = float(pulse.amplitude) * np.exp(1j * float(pulse.phase))
    out, off = [], 0.0
    for k, port in enumerate(ports):
        on = locate(grid, port)
        name = E_NAMES[on.axis]
        near = cells_field(data[NEAR + "port " + port.name], grid,
                           [(a, a + n) for a, n in zip(on.lo, on.n)])[name]
        weight = (on.voltage_weights()[..., None] / UM * np.cos(np.pi * freqs * dt)) / unit
        off = max(off, float(np.abs(np.conj(np.sum(weight * near, axis=(0, 1, 2))) - v[k]).max()))
        out.append(Slope(name, on.lo, np.asarray(freqs), np.conj(weight * slope[k])))
    if off > SAME * float(np.abs(v).max()):
        raise NotImplementedError(f"the port voltages do not follow from the fields on the ports (off "
                                  f"by {off:.1e}): there is no gradient for an objective of them")
    return out


def of_modes(sim, grid, item, slope: np.ndarray) -> list[Slope]:
    """``slope`` belongs to ``ModeData.amps``, over ``(direction, f, mode_index)``.

    An amplitude is ``1/4 sum(e* x H + E x h*) . dS`` over the cells of the plane, or, for a monitor
    without ``conjugated_dot_product``, ``sum(e x H + E x h) . dS / sum(2 e x h) . dS``, with H
    interpolated to the plane from both sides (:func:`openem.scene.guided.amplitudes`)."""
    from openem import waveguide
    from openem.scene import guided

    this = guided.cut(sim, grid, item.monitor)
    s, freqs = this.section, frequencies(item.monitor)
    spec, conjugate = item.monitor.mode_spec, item.monitor.conjugated_dot_product
    modes = guided.over_frequencies(this, spec, freqs)
    backward = guided.backward(this, spec, freqs, modes)
    shape = modes[0].E.shape[1:3]
    e = np.zeros((2, *shape, freqs.size), dtype=np.complex128)
    h = np.zeros_like(e)
    for f, (freq, here, there) in enumerate(zip(freqs, modes, backward)):
        parts = guided.through_plane(this, here, float(freq))
        turn = guided.to_the_plane(this, here, float(freq), item.monitor.center[s.normal])
        for m in np.flatnonzero(np.any(slope[:, f] != 0.0, axis=0)):
            for d, (all_of, part) in enumerate(((here, parts[m]), (there, parts[m].conj()))):
                if slope[d, f, m] == 0.0:
                    continue
                mode = guided._picked(all_of, [m])
                power = waveguide.overlap(mode, mode.E, mode.H, conjugate)[0, 0]
                area = waveguide._areas(mode)
                em, hm = mode.E[..., 0], mode.H[..., 0]           # the conjugate of the weights
                if conjugate:
                    share = 0.25 if d == 0 else -0.25
                else:
                    share = 0.5 / np.sum(area[0] * em[0] * hm[1] - area[1] * em[1] * hm[0])
                    em, hm = em.conj(), hm.conj()
                scale = slope[d, f, m] * np.conj(share / power)
                if turn is not None:
                    scale *= np.conj(turn[m] if d == 0 else 1.0 / turn[m])
                e[0, ..., f] += scale * area[0] * hm[1]
                e[1, ..., f] -= scale * area[1] * hm[0]
                h[1, ..., f] += scale / np.conj(part) * area[0] * em[0]
                h[0, ..., f] -= scale / np.conj(part) * area[1] * em[1]
    x = grid.axes[s.normal]
    first = max(s.at - 1, 0)
    beside = _to_target(x.centers[first:s.at + 1], x.edges[s.at:s.at + 1])[0]
    start = [None] * 3
    for a, (lo, _) in zip(s.axes, s.whole):
        start[a] = lo
    out = []
    for letter, fields in (("E", e), ("H", h)):
        for c, a in enumerate(s.axes):
            plane = fields[c] if s.axes[0] < s.axes[1] else fields[c].swapaxes(0, 1)
            along = np.ones(1) if letter == "E" else beside
            start[s.normal] = s.at if letter == "E" else first
            out.append(Slope(letter + "xyz"[a], tuple(start), freqs,
                             np.stack([w * plane for w in along], axis=s.normal)))
    return out


class _Orders(NamedTuple):
    """How a diffraction monitor makes ``Etheta`` and ``Ephi`` of its orders at one frequency from
    the four phasors of its plane: for each phasor the sums over the period along both axes, at the
    positions of its samples, and the areas; and for each order the four weights of either field."""

    along: tuple
    areas: tuple
    theta: tuple
    phi: tuple


def _orders(grid, item, plane, freq: float) -> _Orders:
    """The plane waves ``exp(i (k1 x1 + k2 x2 + kz n))`` of the orders in the tangential fields:
    the part that travels along ``normal_dir`` is separated from the other one by the ratio of E
    and H, which is ``k/(eps w)`` for the field in the plane of incidence and ``w mu/k`` for the
    one across it, with ``k`` the component of the wave vector along the normal."""
    from openem.cpml import EPSILON_0

    t1, t2 = transverse_axes(plane.axis)
    index = float(np.sqrt(complex(item.medium.eps_model(freq))).real)
    k0 = 2 * np.pi * freq / C_0
    mu0 = 1.0 / (EPSILON_0 * C_0 ** 2)
    sums, sizes, k = [], [], []
    for t, period, shift, letter in zip((t1, t2), item.sim_size, item.bloch_vecs, "xy"):
        x = grid.axes[t]
        edges, middle = ((np.zeros(1), np.zeros(1)) if x.is_flat else
                         (q - item.monitor.center[t] * UM for q in (x.edges[:-1], x.centers)))
        k.append((np.asarray(item.Etheta[f"orders_{letter}"].values) + shift) * 2 * np.pi / (period * UM))
        sums.append([np.exp(-1j * np.outer(k[-1], at)) for at in (edges, middle)])
        sizes.append([d / (period * UM) for d in flux.axis_dl(x)])
    areas = (np.outer(sizes[0][0], sizes[1][1]), np.outer(sizes[0][1], sizes[1][0]))
    k1, k2 = np.meshgrid(*k, indexing="ij")
    across = np.hypot(k1, k2)
    travels = across < index * k0
    kz = np.sqrt(np.where(travels, (index * k0) ** 2 - across ** 2, 1.0))
    cos_phi = np.where(across > 0, k1 / np.where(across > 0, across, 1.0), 1.0)
    sin_phi = np.where(across > 0, k2 / np.where(across > 0, across, 1.0), 0.0)
    way = float(plane.normal_dir)
    handed = -1.0 if plane.axis == 1 else 1.0
    shift = way * kz * (item.monitor.center[plane.axis] * UM - grid.axes[plane.axis].edges[plane.plane_index])
    scale = np.where(travels, 0.5 * np.sqrt(np.prod(item.sim_size)) * way * np.exp(1j * shift),
                     0.0)
    ratio_p = way * kz / (2 * np.pi * freq * EPSILON_0 * index ** 2)
    ratio_s = way * 2 * np.pi * freq * mu0 / kz
    # in the plane of incidence: E along p = (cos, sin), H along s = handed (-sin, cos)
    theta = (scale * cos_phi, scale * sin_phi,
             -scale * ratio_p * handed * sin_phi, scale * ratio_p * handed * cos_phi)
    # across it: E along (-sin, cos), and H along p
    cosine = scale * kz / (index * k0)
    phi = (-cosine * sin_phi, cosine * cos_phi,
           -cosine * ratio_s * handed * cos_phi, -cosine * ratio_s * handed * sin_phi)
    # E along the first axis and H along the second lie between two edges of the first axis, the
    # other two between two edges of the second
    first, second = (sums[0][1], sums[1][0]), (sums[0][0], sums[1][1])
    return _Orders((first, second, second, first), (areas[0], areas[1], areas[1], areas[0]), theta, phi)


def of_diffraction(sim, grid, data, item, slopes: dict) -> list[Slope]:
    """``slopes`` belong to ``Etheta`` and ``Ephi`` of ``DiffractionData``, over ``(orders_x,
    orders_y, f)``."""
    plane, = planes(sim, grid, item.monitor)
    phasors = _tangential(data, grid, plane)
    maps = [_orders(grid, item, plane, float(f)) for f in plane.freqs]
    made = np.zeros((2, *item.Etheta.shape), dtype=np.complex128)
    for f, m in enumerate(maps):
        orders = [m.along[q][0] @ (phasors[q, f] * m.areas[q]) @ m.along[q][1].T for q in range(4)]
        for p, weights in enumerate((m.theta, m.phi)):
            made[p, ..., f] = sum(w * o for w, o in zip(weights, orders))
    factor = _agree(made, np.stack([item.Etheta.values, item.Ephi.values]), item.monitor.name)
    back = np.zeros_like(phasors)
    for f, m in enumerate(maps):
        for q in range(4):
            order = sum(np.conj(w[q]) * slopes[name][..., f]
                        for name, w in (("Etheta", m.theta), ("Ephi", m.phi)) if name in slopes)
            back[q, f] = factor * m.areas[q] * (m.along[q][0].conj().T @ order @ m.along[q][1].conj())
    return _from_tangential(grid, plane, back)


def slopes(sim, grid, data, item, found: dict) -> list[Slope]:
    """The slopes with respect to the samples of the grid that follow from those with respect to
    the arrays of one monitor, ``found = {name of the array: slopes}``."""
    from openem.scene.kinds import name_of

    kind = name_of(item.monitor)
    if kind == "ModeMonitor":
        return of_modes(sim, grid, item, found["amps"])
    if kind == "FluxMonitor":
        return of_flux(sim, grid, data, item, found["flux"])
    if kind == "DiffractionMonitor":
        return of_diffraction(sim, grid, data, item, found)
    return [s for name, slope in found.items() for s in of_field(sim, grid, item, name, slope)]
