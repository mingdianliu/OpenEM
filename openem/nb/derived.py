# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The data of the monitors that :mod:`openem.scene.derived` replaces by others for the run."""

from __future__ import annotations

import numpy as np

from openem import colocate, normalize
from openem.cpml import ETA_0, MU_0
from openem.grid import normal_axis
from openem.model import COMPONENTS, MODE_PLANE_SUFFIX
from openem.scene import beams, derived, media, modes
from openem.scene.kinds import is_a, library
from openem.units import UM


class Fields:
    """The fields that the monitor ``name`` of a run recorded, in the units of the data."""

    def __init__(self, sim, sc, ours, name: str, divisor: np.ndarray):
        self.sim, self.sc = sim, sc
        self.spec = next(m for m in sc.field_monitors if m.name == name)
        self.freqs = np.asarray(self.spec.freqs, dtype=np.float64)
        self.raw = np.asarray(ours[f"fld:{name}"]) / divisor[None, :, None, None, None]

    def around(self, comp: str, targets: list[np.ndarray], factor=None):
        """``(values (nf, i, j, k), coordinates)`` of a component where it is known, in metres,
        with the neighbouring periods that ``targets`` reach into. ``factor`` multiplies the
        values, cell by cell."""
        spec = self.spec
        values = self.raw[COMPONENTS.index(comp)]
        if factor is not None:
            values = values * factor[(slice(None), *(slice(o, o + n) for o, n in
                                                     zip(spec.origin, spec.box)))]
        return colocate.with_neighbours(
            self.sc, values, colocate.sample_coords(self.sc.grid, spec.origin, spec.box, comp),
            spec.origin, targets, self.freqs)

    def on_grid(self, comp: str, targets: list[np.ndarray], edges=None) -> np.ndarray:
        """``(nf, i, j, k)`` on the points of three coordinate vectors (m)."""
        values, src = self.around(comp, targets)
        return colocate.interp_to(values, src, [np.clip(t, s[0], s[-1])
                                                for t, s in zip(targets, src)], edges)

    def at_points(self, comp: str, at: np.ndarray, factor=None) -> np.ndarray:
        """``(n, nf)`` at the points ``at``, ``(n, 3)`` in metres."""
        values, src = self.around(comp, list(at.T), factor)
        corner, part = [], []
        for x, c in zip(at.T, src):
            i = np.clip(np.searchsorted(c, x, side="right") - 1, 0, max(c.size - 2, 0))
            up = np.minimum(i + 1, c.size - 1)
            width = np.where(up > i, c[up] - c[i], 1.0)
            corner.append((i, up))
            part.append(np.clip((x - c[i]) / width, 0.0, 1.0))
        out = 0.0
        for ends in np.ndindex(2, 2, 2):
            weight = np.prod([p if e else 1.0 - p for p, e in zip(part, ends)], axis=0)
            out = out + weight * values[(slice(None), *(c[e] for c, e in zip(corner, ends)))]
        return out.T


def divisor(sim, sc, freqs, denorm) -> np.ndarray:
    """What the recorded fields are divided by; ``denorm`` is the factor that the data keep."""
    out = np.asarray(normalize.field_norm(sc, freqs), dtype=np.complex128)
    return out if denorm is None else out / denorm


# ------------------------------------------------------------------------------- beams

def overlap_data(sim, sc, mon, ours, denorm, edges, coords_of):
    """FieldOverlapData: how much of the field on the plane of ``mon`` travels as its beam.

    A beam of unit power through the plane has the field ``(E0, H0)``. With

        <0, 1> = 1/4 int (E0* x H1 + E1 x H0*) . dS

    the amplitude is ``<0, 1> / <0, 0>``: the beam itself gives 1, and the wave that goes back along
    the same path, for which ``E`` is the complex conjugate and ``H`` minus that, gives 0. The
    amplitude "-" is that of the beam sent the other way. Without ``conjugated_dot_product`` the
    first factors are not conjugated and there is no division, as the product of a beam with
    itself may then vanish."""
    lib, axis = library(sim), normal_axis(mon.size)
    t1, t2 = (axis + 1) % 3, (axis + 2) % 3
    freqs = np.atleast_1d(np.asarray(mon.freqs, dtype=np.float64))
    recorded = Fields(sim, sc, ours, mon.name + MODE_PLANE_SUFFIX, divisor(sim, sc, freqs, denorm))
    nodes, weights = _nodes(sc.grid, mon, axis)
    area = np.multiply.outer(weights[0], np.multiply.outer(weights[1], weights[2]))
    names = [f + "xyz"[t] for f in "EH" for t in (t1, t2)]
    field = {n: recorded.on_grid(n, [x * UM for x in nodes], edges) for n in names}
    conjugate = bool(getattr(mon, "conjugated_dot_product", True))

    def product(a, b):
        first = {n: np.conj(v) if conjugate else v for n, v in a.items()}
        e1, e2, h1, h2 = names
        return 0.25 * np.sum(area * (first[e1] * b[h2] - first[e2] * b[h1]
                                     + b[e1] * first[h2] - b[e2] * first[h1]))

    store, kept = getattr(mon, "store_fields_direction", None), {}
    amps = np.zeros((2, freqs.size, 1), dtype=np.complex128)
    for i, freq in enumerate(freqs):
        index = modes._bg_index(sim, float(freq), mon.center)
        for d, direction in enumerate("+-"):
            fields = beams.on_points(mon, index, float(freq), direction=direction)
            beam = {n: np.asarray(v).reshape([x.size for x in nodes]) for n, v in
                    fields(*nodes).items() if n in names}
            unit = {n: np.conj(v) if not conjugate else v for n, v in beam.items()}
            power = float(np.real(product(unit, beam)))
            beam = {n: v / np.sqrt(abs(power)) for n, v in beam.items()}
            amps[d, i, 0] = product(beam, {n: v[i] for n, v in field.items()}) * np.sign(power)
            if direction == store:
                for name in COMPONENTS:
                    at = coords_of(name)
                    kept.setdefault(name, []).append(
                        np.asarray(fields(*at)[name]).reshape([np.size(x) for x in at])
                        / np.sqrt(abs(power)))
    profiles = {}
    if store is not None:
        for name, values in kept.items():
            profiles[name] = lib.ScalarFieldDataArray(np.stack(values, axis=-1), coords=dict(
                zip("xyzf", (*coords_of(name), freqs))))
    return lib.FieldOverlapData(
        monitor=mon, grid_expanded=sim.discretize_monitor(mon),
        amps=lib.ModeAmpsDataArray(amps, coords=dict(direction=["+", "-"], f=freqs,
                                                     mode_index=[0])), **profiles)


def _nodes(grid, mon, normal: int) -> tuple[list, list]:
    """The points of the plane of ``mon`` where its fields are multiplied (um), those of the grid
    and its two ends along each axis, and the weights of the trapezoidal rule. An axis along which
    nothing varies counts as one micrometre."""
    nodes, weights = [], []
    for a, (low, high) in enumerate(zip(*mon.bounds)):
        lines = np.asarray(grid.axes[a].edges, dtype=np.float64) / UM
        low, high = max(float(low), lines[0]), min(float(high), lines[-1])
        if a == normal or not high > low:
            nodes.append(np.array([float(mon.center[a])]))
            weights.append(np.ones(1))
            continue
        tiny = 1e-6 * (high - low) / lines.size
        x = np.concatenate([[low], lines[(lines > low + tiny) & (lines < high - tiny)], [high]])
        half = 0.5 * np.diff(x)
        nodes.append(x)
        weights.append(np.concatenate([half, [0.0]]) + np.concatenate([[0.0], half]))
    return nodes, weights


# ---------------------------------------------------------------------- clouds of points

def _at_points(sim, sc, ours, mon, at, names, denorm) -> dict[str, np.ndarray]:
    """``{component: (n, nf)}``. ``Dx`` is ``Ex`` times the permittivity where ``Ex`` is known."""
    freqs = np.atleast_1d(np.asarray(mon.freqs, dtype=np.float64))
    scale = divisor(sim, sc, freqs, denorm)
    out = {n: np.zeros((len(at), freqs.size), dtype=np.complex128) for n in names}
    held = media.as_solved(sim)
    eps = {n: np.stack([media.epsilon_complex(held, "E" + n[1], float(f)) for f in freqs])
           for n in names if n[0] == "D"}
    for name, which, _, _ in derived.boxes(sim, mon.name, at):
        fields = Fields(sim, sc, ours, name, scale)
        for n in names:
            comp = "E" + n[1] if n[0] == "D" else n
            out[n][which] = fields.at_points(comp, at[which] * UM, eps.get(n))
    return out


def point_cloud_data(sim, sc, mon, ours, denorm):
    """PointCloudFieldData: the fields at the points, from the eight places around each."""
    lib, at = library(sim), derived.points(mon)
    found = _at_points(sim, sc, ours, mon, at, [str(f) for f in mon.fields], denorm)
    coords = dict(index=np.arange(len(at)), f=np.atleast_1d(np.asarray(mon.freqs, dtype=float)))
    return lib.PointCloudFieldData(
        monitor=mon, points=mon.points,
        **{n: lib.IndexedFreqDataArray(v, coords=coords) for n, v in found.items()})


def point_cloud_permittivity(sim, sc, mon):
    """PointCloudPermittivityData: at the place of each component that is nearest to the point."""
    lib, at = library(sim), derived.points(mon)
    freqs = np.atleast_1d(np.asarray(mon.freqs, dtype=np.float64))
    coords = dict(index=np.arange(len(at)), f=freqs)
    out, held = {}, media.as_solved(sim)
    for a in "xyz":
        places = colocate.sample_coords(sc.grid, (0, 0, 0), sc.grid.shape, "E" + a)
        cells = tuple(np.argmin(np.abs(x[None, :] - p[:, None] * UM), axis=1)
                      for x, p in zip(places, at.T))
        values = np.stack([media.epsilon_complex(held, "E" + a, float(f))[cells] for f in freqs], 1)
        pec = getattr(sc, f"pec_e{a}")
        if pec is not None:
            values[np.isin(np.ravel_multi_index(cells, sc.grid.shape), pec)] = -1.0e8
        out[f"eps_{a}{a}"] = lib.IndexedFreqDataArray(values, coords=coords)
    return lib.PointCloudPermittivityData(monitor=mon, points=mon.points, **out)


def dipole_emission_data(sim, sc, mon, ours, denorm):
    """DipoleEmissionData: the power per solid angle that a dipole at each point sends towards the
    place where the plane wave of the box source comes from, in the polarization of the wave.

    By reciprocity a dipole ``p`` in the presence of the structures radiates there the field that
    a dipole in the bare medium would with ``p . E / E0`` for its component along the field, where
    ``E`` is the field of the wave at the point and ``E0`` its amplitude:

        U / |p|^2 = n w^4 mu0^2 / (32 pi^2 eta0) |E / E0|^2

    The moment is in C um."""
    lib, at = library(sim), derived.points(mon)
    if len(sim.sources) != 1 or not is_a(sim.sources[0], "TFSF"):
        raise NotImplementedError(f"the DipoleEmissionMonitor {mon.name} needs a TFSF source, and "
                                  "no other, for the wave from the direction it looks at")
    wave = sim.sources[0]
    freqs = np.atleast_1d(np.asarray(mon.freqs, dtype=np.float64))
    index = np.array([modes._bg_index(sim, float(f), wave.center) for f in freqs])
    sine = np.sin(float(wave.angle_theta)) * np.ones(freqs.size)
    if sine[0] and not is_a(getattr(wave, "angular_spec", None), "FixedAngleSpec"):
        # the wave vector along the plane of injection is the same at every frequency
        f0 = float(wave.source_time.freq0)
        sine = sine * f0 * modes._bg_index(sim, f0, wave.center) / (freqs * index)
    # one watt per square micrometre along the axis of injection
    unit = np.sqrt(2.0 * ETA_0 / (index * np.sqrt(1.0 - sine ** 2)))
    e = _at_points(sim, sc, ours, mon, at, ["Ex", "Ey", "Ez"], denorm)
    share = np.stack([np.abs(e[c] / unit) ** 2 for c in ("Ex", "Ey", "Ez")], axis=1)
    per_moment = (index * (2.0 * np.pi * freqs) ** 4 * MU_0 ** 2 / (32.0 * np.pi ** 2 * ETA_0)
                  * UM ** 2)
    intensity = share * per_moment                                   # (points, axes, freqs)
    weights = np.asarray(mon.position_weights, dtype=np.float64)
    weights = np.broadcast_to(weights if weights.ndim == 2 else weights[:, None], (len(at), 3))
    coords = dict(dipole_axis=["x", "y", "z"], f=freqs)
    out = {"radiation_intensity": lib.DipoleEmissionDataArray(
        np.einsum("pa,paf->af", weights, intensity), coords=coords)}
    chosen = [int(i) for i in mon.store_position_indexes]
    if chosen:
        out["radiation_intensity_at_positions"] = lib.DipoleEmissionPositionDataArray(
            intensity[chosen], coords=dict(index=chosen, **coords))
    return lib.DipoleEmissionData(monitor=mon, **out)
