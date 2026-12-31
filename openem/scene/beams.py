# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The fields of beams, for the sources that send one in and the monitors that ask how much of a
field travels as one.

**Gaussian beams**, from the paraxial wave equation. Along the axis of a beam a round Gaussian profile stays one, with the complex beam parameter
``q = l - i zR`` at the distance ``l`` from the waist, where ``zR = k w0^2 / 2`` is the Rayleigh
range of a waist of radius ``w0`` (A. E. Siegman, Lasers, University Science Books 1986, chapters
16 and 17, written here for ``exp(-i w t)``). An elliptic beam is the product of one such factor
for each of the two directions across the axis. The electric field points the same way everywhere
and the magnetic field is that of a plane wave along the axis: the formulas hold for waists and the magnetic field is that of a plane wave along the axis: the formulas hold for waists that
are wide against the wavelength in the medium.

**The focus of a lens**, from the plane waves that the lens sends there (B. Richards and E. Wolf,
Proc. R. Soc. A 253, 358, 1959): one from every point of the pupil, with the field turned by the
refraction and the strength that a lens free of spherical aberration and coma gives it.
"""

from __future__ import annotations

import numpy as np

from openem.cpml import ETA_0
from openem.scene.kinds import is_a, is_own, library
from openem.scene.waves import plane_wave_field, polarization, travel
from openem.units import C_UM


def gaussian_beam_field(src, index: float, freq: float, x, y, z, pol_angle: float | None = None,
                        direction: str | None = None) -> dict:
    """The six field components of the beam of ``src``, a GaussianBeam or an
    AstigmaticGaussianBeam or the monitor of one, on the points of three coordinate vectors (um),
    ``{"Ex": (nx, ny, nz) complex, ...}``: unit electric field and no phase at the centre of the
    source, in a medium of refractive index ``index``, with ``exp(-i w t)``. The angles are those
    of :mod:`openem.scene.waves`; ``pol_angle`` and ``direction`` stand in for those of the source.

    The waist lies ``waist_distance`` along the axis of the beam from the centre of the source,
    towards lower coordinates when that is positive, whichever way the beam travels. The two
    waists of an elliptic beam belong to the direction in the plane of incidence, across the axis,
    and to the one normal to that plane.
    """
    if is_a(src, "AstigmaticGaussianBeam", "AstigmaticGaussianOverlapMonitor"):
        radii, distances = src.waist_sizes, src.waist_distances
    else:
        radii, distances = [src.waist_radius] * 2, [src.waist_distance] * 2
    k = 2.0 * np.pi * freq / C_UM * index
    k_hat, e = travel(src, direction), _electric(src, pol_angle)
    h = np.cross(k_hat, e) * index / ETA_0
    points = np.meshgrid(*(np.asarray(v, dtype=np.float64).ravel() - float(c)
                           for v, c in zip((x, y, z), src.center)), indexing="ij", sparse=True)

    def along(direction):
        return sum(d * r for d, r in zip(direction, points))

    p = polarization(src, 0.0)
    onward = 1.0 if str(src.direction if direction is None else direction) == "+" else -1.0
    ahead = along(k_hat)
    wave = np.exp(1j * k * ahead)
    for across, radius, distance in zip((p, np.cross(k_hat, p)), radii, distances):
        start = onward * float(distance) - 0.5j * k * float(radius) ** 2     # q at the source
        q = start + ahead
        wave = wave * np.sqrt(start / q) * np.exp(0.5j * k * along(across) ** 2 / q)
    return {f"{f}{a}": v * wave for f, vec in (("E", e), ("H", h)) for a, v in zip("xyz", vec)}


def _electric(src, pol_angle: float | None) -> np.ndarray:
    """:func:`openem.scene.waves.polarization` for a source or a monitor."""
    return polarization(src, float(src.pol_angle) if pol_angle is None else pol_angle)


def thin_lens_field(src, index: float, freq: float, x, y, z, pol_angle: float | None = None,
                    direction: str | None = None) -> dict:
    """The six field components of the focused beam of ``src``, a ThinLensBeam or the monitor of
    one, as in :func:`gaussian_beam_field` but for a common factor.

    The pupil is a disk in the sine of the angle to the axis, up to ``numerical_aperture`` over the
    refractive index. It is lit evenly, or, without ``fill_lens``, by a Gaussian beam whose field
    has fallen to 1/e^2 at ``beam_diameter`` over ``lens_diameter`` of the radius of the pupil.
    """
    edge = float(src.numerical_aperture) / index
    if not edge < 1.0:
        raise ValueError(f"the numerical aperture {float(src.numerical_aperture):g} is not below "
                         f"the refractive index {index:g} in front of the lens")
    k = 2.0 * np.pi * freq / C_UM * index
    k_hat, e0, p = travel(src, direction), _electric(src, pol_angle), polarization(src, 0.0)
    s = np.cross(k_hat, p)
    samples = src.num_plane_waves
    samples = [int(v) for v in (samples if np.ndim(samples) else (samples, samples))]
    u, v = (np.ravel(m) for m in np.meshgrid(
        *((2.0 * np.arange(n) + 1.0) / n - 1.0 for n in samples), indexing="ij"))
    radius = np.hypot(u, v)
    u, v, radius = (m[radius <= 1.0] for m in (u, v, radius))
    strength = np.ones(u.size)
    if not src.fill_lens:
        strength = np.exp(-2.0 * (radius * float(src.lens_diameter)
                                  / float(src.beam_diameter)) ** 2)
    sine = edge * radius
    cosine = np.sqrt(1.0 - sine ** 2)
    turn = np.where(radius > 0, radius, 1.0)
    cos_phi, sin_phi = np.where(radius > 0, u / turn, 1.0)[:, None], (v / turn)[:, None]
    outward, around = cos_phi * p + sin_phi * s, cos_phi * s - sin_phi * p
    to = sine[:, None] * outward + cosine[:, None] * k_hat
    leaning = cosine[:, None] * outward - sine[:, None] * k_hat
    e = (outward @ e0)[:, None] * leaning + (around @ e0)[:, None] * around
    h = np.cross(to, e) * index / ETA_0

    onward = 1.0 if str(src.direction if direction is None else direction) == "+" else -1.0
    focus = np.asarray(src.center, dtype=np.float64) - onward * float(src.waist_distance) * k_hat
    tangential = [a for a in range(3) if a != int(np.argmin(np.abs(src.size)))]
    for a, shift in zip(tangential, src.lens_offset):
        focus[a] += float(shift)
    factors = [np.exp(1j * k * to[:, a:a + 1] * (np.asarray(r, dtype=np.float64).ravel() - focus[a]))
               for a, r in enumerate((x, y, z))]
    weight = strength / np.sqrt(cosine)
    out = {}
    for name, vec in (("E", e), ("H", h)):
        for a, comp in enumerate("xyz"):
            out[name + comp] = np.einsum("w,wi,wj,wk->ijk", weight * vec[:, a], *factors,
                                         optimize=True)
    return out


#: The beam of every source and monitor: the class of the same field in Tidy3D's library, what
#: that class wants to know besides the place, the angles and the frequency, and the function here.
_BEAMS = {
    "PlaneWave": ("PlaneWaveBeamProfile", (), plane_wave_field),
    "GaussianBeam": ("GaussianBeamProfile", ("waist_radius", "waist_distance"),
                     gaussian_beam_field),
    "AstigmaticGaussianBeam": ("AstigmaticGaussianBeamProfile",
                               ("waist_sizes", "waist_distances"), gaussian_beam_field),
    "ThinLensBeam": ("ThinLensProfile", (
        "numerical_aperture", "waist_distance", "fill_lens", "lens_diameter", "beam_diameter",
        "num_plane_waves", "lens_offset"), thin_lens_field)}
_BEAMS |= {f"{name}OverlapMonitor": _BEAMS[f"{name}Beam"]
           for name in ("Gaussian", "AstigmaticGaussian", "ThinLens")}


def on_points(beam, index: float, freq: float, pol_angle: float | None = None,
              direction: str | None = None):
    """The field of ``beam``, a source or a monitor, as a function of three coordinate vectors
    (um) that returns ``{"Ex": (nx, ny, nz) complex, ...}``. For an object of Tidy3D it is that of
    the profile class of its library. ``pol_angle`` and ``direction`` stand in for those of the
    beam."""
    name = next(n for n in _BEAMS if is_a(beam, n))
    profile, extra, field = _BEAMS[name]
    if is_own(beam):
        if name != "PlaneWave":
            return lambda x, y, z: field(beam, index, freq, x, y, z, pol_angle, direction)
        return lambda x, y, z: field(beam, index, freq, x, y, z, pol_angle)
    theirs = getattr(library(beam), profile)(
        center=beam.center, size=beam.size, resolution=10.0,
        **{k: getattr(beam, k) for k in extra}, freqs=[freq],
        direction=str(beam.direction if direction is None else direction),
        pol_angle=float(beam.pol_angle if pol_angle is None else pol_angle),
        angle_theta=float(beam.angle_theta), angle_phi=float(getattr(beam, "angle_phi", 0.0)))

    def fields(x, y, z):
        # the coordinates are cast to complex128 to dodge a dtype bug on real ones
        return theirs._beam_fields_on_component_grid(
            **{a: np.asarray(v, dtype=np.complex128) for a, v in zip("xyz", (x, y, z))},
            background_n=np.array([index]))
    return fields
