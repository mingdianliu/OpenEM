# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Light that makes its own second harmonic in media whose polarization has a part that goes as the square of
the field. ``validation.comsol`` tells what the examples share."""

from __future__ import annotations

import time

import numpy as np

from openem import em
from validation.comsol.beams import SIDES, _extent, _flat, _slab
from validation.comsol.gratings import _result
from validation.comsol.optics import C0, _run
from validation.comsol.planar import _even

#: What the pages report: read off their plots and the ends of their colour scales.
PUBLISHED = {
    "second_harmonic_generation": {"values": {
        "nonlinearity, F/V": 1e-17,
        "highest field after 61 fs, kV/m": 30.6, "highest field after 90 fs, kV/m": 29.4,
        "lowest field after 61 fs, kV/m": -28.5, "lowest field after 90 fs, kV/m": -24.0,
        "second harmonic over the first": 0.146, "third over the first": 0.036,
        "fourth over the first": 0.011}},
    # photons per area and time at the two ends of the nonlinear part, 1e25 / (m^2 s)
    "second_harmonic_generation_frequency_domain": {"values": {
        "first harmonic at 1.6 um": 16.07, "second harmonic at 1.6 um": 0.0,
        "first harmonic at 13.3 um": 5.15, "second harmonic at 13.3 um": 5.45,
        "first harmonic at 25 um": 0.58, "second harmonic at 25 um": 7.75}},
}


def second_harmonic_generation(out, fine: float = 1.0, d33: float = 1e-17) -> dict:
    """"Second Harmonic Generation of a Gaussian Beam": a pulse of 10 fs of a beam of 1.06 um of wavelength,
    with a waist of 2 um and 30 kV/m in it, runs 20 um through a medium with ``P = d33 Ez^2`` and no
    dispersion. With the ``d33`` of the page and of its file, in F/V, such a wave breaks after
    ``eps0 / (k d33 E)`` = 5 um, since nothing slows the harmonics down. Until then, up to 38 fs, the field
    is that of a second solver, with finite elements, that was written for this check: to 1 %, which is as
    near as the two are without ``d33``. From then on the equations have no smooth solution. At the front
    stand spikes that no cells resolve, which are the lowest field here; the highest lies away from them. The
    figures of the page show a wave that does not break. With its own elements and steps the second solver
    has one that does, so the figures do not belong to the ``d33`` that the page states: they fit -1.13e-18,
    which is found from them and proves nothing."""
    started, wl, waist, top, step = time.time(), 1.06, 2.0, 0.03, 0.01 / fine
    f0, lasts = C0 / wl, 10e-15
    crests = 2.22                           # where the page has them in the pulse, by a run without ``d33``
    wide = np.sqrt(2) / (2 * np.pi * lasts)                                 # exp(-(t / lasts)^2)
    power = top ** 2 / (2 * em.ETA_0) * waist * np.sqrt(np.pi / 2)            # W per um along z
    crystal = em.Medium(nonlinear_spec=em.NonlinearSpec(models=[
        em.SecondOrderSusceptibility(chi2=d33 / 8.8541878128e-12 * 1e6)]))
    x, y = _even(-11, 11, step), _even(-7, 7, step)

    def picture(name, when):
        return em.FieldTimeMonitor(name=name, center=(0, 0, 0), size=(20, 12, 0), fields=["Ez"],
                                   start=when, stop=when, interval=1)

    data, cells = _run(
        out, "pulse", **_extent(x, y), grid_spec=_flat(x, y), boundary_spec=SIDES, run_time=125e-15,
        shutoff=0, structures=[_slab((-10 + step, 10.5), (-7, 7), crystal)],
        sources=[em.GaussianBeam(
            center=(-10, 0, 0), size=(0, 13, em.inf), direction="+", waist_radius=waist, waist_distance=-10,
            pol_angle=np.pi / 2, source_time=em.GaussianPulse(
                freq0=f0, fwidth=wide, offset=25e-15 * 2 * np.pi * wide, amplitude=np.sqrt(power),
                phase=crests))],
        monitors=[em.FieldTimeMonitor(name="end", center=(10, 0, 0), size=(0, 0, 0), fields=["Ez"],
                                      start=60e-15, stop=120e-15, interval=1),
                  picture("at61", 61e-15), picture("at90", 90e-15)])
    ez = data["end"].Ez
    t, e = ez.t.values, ez.values.ravel()
    f = np.linspace(0, 5 * f0, 2001)
    size = np.abs(np.exp(2j * np.pi * f[:, None] * t) @ e) * (t[1] - t[0])
    peak = [size[np.abs(f - n * f0) < 0.3 * f0].max() for n in (1, 2, 3, 4)]
    shots = {n: data[n].Ez.values.squeeze() for n in ("at61", "at90")}
    return _result(out, "second_harmonic_generation", fine, cells, started, {
        "nonlinearity, F/V": d33,
        "highest field after 61 fs, kV/m": float(1e3 * shots["at61"].max()),
        "highest field after 90 fs, kV/m": float(1e3 * shots["at90"].max()),
        "lowest field after 61 fs, kV/m": float(1e3 * shots["at61"].min()),
        "lowest field after 90 fs, kV/m": float(1e3 * shots["at90"].min()),
        **{f"{name} over the first": float(p / peak[0])
           for name, p in zip(("second harmonic", "third", "fourth"), peak[1:])},
        "lowest frequencies over the first": float(size[f < 0.3 * f0].max() / peak[0])},
        t=t, end=e, f=f, spectrum=size, **shots)


def second_harmonic_generation_frequency_domain(out, fine: float = 1.0) -> dict:
    """"Second Harmonic Generation in the Frequency Domain": a plane wave of 30 MW/m^2 and 1.064 um in 23.4 um
    of a medium with ``d = 1e-18 C/V^2`` and an index of 1. The page solves for two frequencies alone. Steps
    in time have all of them, and without dispersion the wave would steepen into a shock; so the medium gets
    two resonances, between which the index is 1 at both frequencies and not at the next ones."""
    started, wl, first = time.time(), 1.064, 1.5 * 1.064
    step = wl / round(54 * fine)
    f0, last, strong = C0 / wl, 25 * wl - 1.5 * wl, 3e-5                    # W/um^2
    a = 1.5                                         # times f0^2 over 2.25 f0^2 - f^2 in the permittivity
    crystal = em.Lorentz(
        eps_inf=1 + a, coeffs=[(a / 2.25, 1.5 * f0, 0), (1.6875 * a / 0.0625, 0.25 * f0, 0)],
        nonlinear_spec=em.NonlinearSpec(models=[
            em.SecondOrderSusceptibility(chi2=2e-18 / 8.8541878128e-12 * 1e6)]))
    x = np.arange(-round(1 / step), round(26 * wl / step) + 1) * step
    end, period = 2.5e-12, 1 / f0
    data, cells = _run(
        out, "wave", **_extent(x, np.array([0, step])), grid_spec=_flat(x, np.array([0, step])), shutoff=0,
        boundary_spec=em.BoundarySpec(
            x=em.Boundary.pml(), y=em.Boundary.periodic(), z=em.Boundary.periodic()),
        run_time=end, structures=[_slab((first, last), (-1, 1), crystal)],
        sources=[em.PlaneWave(center=(0, 0, 0), size=(0, em.inf, em.inf), direction="+", pol_angle=0,
                              source_time=em.ContinuousWave(freq0=f0, fwidth=0.02 * f0,
                                                            amplitude=np.sqrt(strong * step)))],
        monitors=[em.FieldTimeMonitor(name="line", center=(12.5 * wl, step / 2, 0), size=(25 * wl, 0, 0),
                                      fields=["Ey"], start=end - 20.5 * period, interval=1)])
    ey = data["line"].Ey.squeeze()
    t, at = ey.t.values, ey.x.values
    values = ey.transpose("t", "x").values

    def parts(chosen):
        """The amplitudes of the harmonics along the line, from the times ``chosen``."""
        turn = 2 * np.pi * f0 * np.arange(5)
        basis = np.concatenate([np.cos(turn * t[chosen, None]), np.sin(turn[1:] * t[chosen, None])], axis=1)
        fit = np.linalg.lstsq(basis, values[chosen], rcond=None)[0]
        return np.concatenate([np.abs(fit[:1]), np.hypot(fit[1:5], fit[5:])])

    half = t < t[-1] - 10 * period
    early, late = parts(half), parts(~half)
    flux = [1e-25 * late[n] ** 2 * 1e12 / (2 * em.ETA_0) / (6.62607015e-34 * n * f0) for n in (1, 2)]
    grow = 2 * np.pi * f0 * 2e-18 / 8.8541878128e-12 * 1e6 * np.sqrt(2 * em.ETA_0 * strong) / (2 * C0)
    whole = 1e-25 * strong * 1e12 / (6.62607015e-34 * f0)
    law = [whole / np.cosh(grow * (at - first)) ** 2, whole / 2 * np.tanh(grow * (at - first)) ** 2]
    named = [(f"{name} harmonic at {shown} um", n, spot) for shown, spot in (
        ("1.6", first), ("13.3", 13.3), ("25", last)) for n, name in enumerate(("first", "second"))]
    return _result(out, "second_harmonic_generation_frequency_domain", fine, cells, started, {
        **{name: float(np.interp(spot, at, flux[n])) for name, n, spot in named},
        "zero frequency, kV/m": float(1e3 * late[0].max()),
        "third harmonic, kV/m": float(1e3 * late[3].max()),
        "still changes by, kV/m": float(1e3 * np.abs(late - early).max())},
        {name: float(np.interp(spot, at, law[n])) for name, n, spot in named},
        x=at, first=flux[0], second=flux[1], amplitudes=late)


MEASURES = (second_harmonic_generation, second_harmonic_generation_frequency_domain)
