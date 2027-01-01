# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Small bodies, layers and beams in light that are computed in all three dimensions: a cylinder under a cloak
of graphene, a dipole over a pile of thin layers, an antenna of nanorods, holes in a film, posts that deflect,
a ring beside a guide, a laser of many layers, beams, bodies on a substrate, and a flat lens. Each function
runs its example in the folder ``out``, with ``fine`` times the cells of its usual mesh, and returns the
numbers under ``values``; those of the pages are in :data:`PUBLISHED`. ``validation.comsol`` tells what the
models share. Lengths are in um."""

from __future__ import annotations

import time

import numpy as np

from openem import em, farfield, resonance
from validation.comsol.gratings import _result
from validation.comsol.modes import _both, _lines
from validation.comsol.optics import C0, _run

ETA0 = 376.730313668

PUBLISHED = {
    # in 1e-10 m^2, read off its figure 4; the text has a reduction by more than 97 % at 3 THz
    "cylinder_graphene_cloak": {"values": {
        "bare at 1 THz": 3.1, "bare at 2 THz": 34.9, "bare at 3 THz": 104.4, "cloaked at 1 THz": 69.1,
        "cloaked at 2 THz": 32.5, "cloaked at 3 THz": 3.0, "cloaked at 4 THz": 73.2}},
    # its figure 5 has the permittivities of very thin layers, which the formulas give as well
    "dipole_near_hyperbolic_metamaterial": {"values": {}},
    # the power per direction, from the lengths of the lobes in its figure 3: a few hundredths uncertain
    "optical_yagi_uda_antenna": {"values": {"power behind over ahead": 0.13}},
    "vertical_cavity_surface_emitting_laser": {"values": {
        "wavelength, nm": 980.3, "threshold gain, 1/cm": 1217.0}},
    # read off its figure 4
    "self_focusing": {"values": {
        "radius at 0 GW/cm2, um": 238.0, "radius at 2 GW/cm2, um": 228.7, "radius at 5 GW/cm2, um": 214.3,
        "radius at 8 GW/cm2, um": 198.5, "radius at 11 GW/cm2, um": 182.1, "radius at 14 GW/cm2, um": 178.6}},
    # the top of the scale of its figure 1
    "orbital_angular_momentum": {"values": {"largest field": 0.61}},
    # its table 1
    "scatterer_on_substrate": {"values": {
        "absorbed at 0 and 0 deg, 1e-14 m2": 9.6, "scattered at 0 and 0 deg, 1e-14 m2": 13.0,
        "absorbed at 30 and 0 deg, 1e-14 m2": 8.2, "scattered at 30 and 0 deg, 1e-14 m2": 12.0,
        "absorbed at 30 and 45 deg, 1e-14 m2": 8.2, "scattered at 30 and 45 deg, 1e-14 m2": 12.0,
        "absorbed at 45 and 45 deg, 1e-14 m2": 6.7, "scattered at 45 and 45 deg, 1e-14 m2": 9.2}},
    # read off its figure 5
    "embedded_scatterer_on_substrate": {"values": {
        "up at 0 deg, V/m": 2.81, "down at 0 deg, V/m": 3.83, "critical ahead at 0 deg, V/m": 4.77,
        "up at 30 deg, V/m": 2.77, "down at 30 deg, V/m": 3.67, "critical ahead at 30 deg, V/m": 5.47,
        "up at 45 deg, V/m": 2.73, "down at 45 deg, V/m": 3.53, "critical ahead at 45 deg, V/m": 5.91,
        "critical behind at 45 deg, V/m": 4.88}},
    # its figure 3 is the Fresnel equations, which its markers show
    "circular_polarization": {"values": {}},
    # read off its figure 6
    "hexagonal_plasmonic_color_filter": {"values": {
        "taken at 565 nm": 0.79, "taken at 575 nm": 0.98, "taken at 595 nm": 0.505, "back at 565 nm": 0.20,
        "back at 575 nm": 0.005, "back at 595 nm": 0.41, "through at 565 nm": 0.008,
        "through at 595 nm": 0.08}},
    "metasurface_beam_deflector_optimization": {"values": {
        "deflected at the start": 0.85, "deflected at the end": 0.92}},
    # read off its figure 3
    "optical_ring_resonator_3d": {"values": {
        "passed at 1.55 um": 0.87, "passed at 1.556 um": 0.70, "passed at 1.56 um": 0.04,
        "passed at 1.562 um": 0.55, "passed at 1.57 um": 0.83}},
    # read off its figure 4; the height of the point on the axis is in a file beside the page and not on it
    "metalens_topology_optimization": {"values": {
        "largest at 550 nm": 5.78, "there at 500 nm": 4.5, "there at 513 nm": 4.24, "there at 533 nm": 4.7,
        "there at 577 nm": 3.67, "there at 590 nm": 3.84}},
}


def _grid(x, y, z) -> dict:
    """The fields of a simulation that say where it lies and what its lines are."""
    lines = (x, y, z)
    return {"center": tuple(0.5 * (a[0] + a[-1]) for a in lines), "size": tuple(a[-1] - a[0] for a in lines),
            "grid_spec": em.GridSpec(**{f"grid_{n}": em.CustomGridBoundaries(coords=a)
                                        for n, a in zip("xyz", lines)})}


OPEN = em.BoundarySpec.all_sides(boundary=em.PML())


# ------------------------------------------------------------------------------- a cloak of graphene

def cylinder_graphene_cloak(out, fine: float = 1.0, thick: float = 1.0) -> dict:
    """"Cloaking of a Cylindrical Scatterer with Graphene": a cylinder with a permittivity of 3.9, a fifth of
    the wavelength at 3 THz across and three long, in a plane wave at 60 degrees to its axis that has its
    electric field in the plane of both, bare and under graphene with a Fermi energy of 0.51 eV and a
    relaxation time of 0.5 ps. Graphene is a sheet; on round walls it is a shell of ``thick`` um here with the
    same conductance. Each frequency is a run of its own, because the angle of a pulse changes with it."""
    started, wave = time.time(), C0 / 3e12
    radius, length, step = wave / 10, 3 * wave, 1.0 / fine
    freqs = np.arange(1, 5) * 1e12
    box = [step * np.ceil(d / step) for d in (radius + 4, length / 2 + 4)]
    near = [(0, step), (box[0] + 2 * step, step), (box[0] + 20, 2 * step), (110, 5)]
    x = _both(*near)
    z = _both((0, step), (box[1] + 2 * step, step), (box[1] + 20, 2 * step), (box[1] + 100, 5))

    def cylinder(more, medium):
        return em.Structure(geometry=em.Cylinder(radius=radius + more / 2, length=length + more, axis=2),
                            medium=medium)

    silica = em.Medium(permittivity=3.9)
    drude = em.Graphene(mu_c=0.51, temp=300, gamma=6.582119569e-16 / (2 * 0.5e-12)).intraband_drude
    coat = em.Drude(eps_inf=1.0, coeffs=[(f / np.sqrt(thick), d) for f, d in drude.coeffs])
    around = [2 * (b + 6 * step) for b in (box[0], box[0], box[1])]

    def run(name, bodies, f):
        light = em.TFSF(size=(2 * box[0], 2 * box[0], 2 * box[1]), injection_axis=0, direction="+",
                        angle_theta=np.radians(30), angle_phi=np.pi / 2, pol_angle=0.0,
                        source_time=em.GaussianPulse(freq0=f, fwidth=f / 8))
        return _run(out, f"{name}_{f / 1e12:g}", **_grid(x, x, z), run_time=36 / f, shutoff=1e-6,
                    symmetry=(0, 1, 0), structures=bodies, sources=[light], boundary_spec=OPEN,
                    subpixel=em.SubpixelSpec(metal=em.VolumetricAveraging()),   # keeps the conductance
                    monitors=[em.FluxMonitor(name="scattered", size=around, freqs=[f]),
                              em.FieldMonitor(name="middle", size=(0, 0, 0), freqs=[f])])

    field = run("empty", [], 3e12)[0]["middle"]                             # how strong the wave is
    sent = sum(float(abs(getattr(field, k).values.item())) ** 2 for k in ("Ex", "Ey", "Ez")) / (2 * ETA0)
    values, curves = {}, {"freq": freqs}
    for name, bodies in (("bare", [cylinder(0, silica)]),
                         ("cloaked", [cylinder(thick, coat), cylinder(-thick, silica)])):
        found = [run(name, bodies, f) for f in freqs]
        cells = found[0][1]
        # from um^2 to 1e-10 m^2
        curves[name] = np.array([1e-2 * abs(float(d["scattered"].flux.item())) / sent for d, _ in found])
        values |= {f"{name} at {f} THz": float(curves[name][f - 1]) for f in (1, 2, 3, 4)}
    values["left at 3 THz"] = values["cloaked at 3 THz"] / values["bare at 3 THz"]
    return _result(out, "cylinder_graphene_cloak", fine, cells, started, values, **curves)


# ------------------------------------------------------------------------------- a pile of thin layers

#: Silver and silica of the page at the wavelengths computed here, n and k (Ciesielski 2017, Gao 2013)
SILVER = {0.48: (0.09234, 2.6353), 0.75: (0.08566, 4.8358)}
SILICA = {0.48: 1.48285, 0.75: 1.47352}


def under_a_dipole(layers, height: float, lam: float, r, z) -> tuple:
    """The field of a dipole along z that stands ``height`` over a pile of ``layers``, pairs (permittivity,
    thickness) from above, in air: the sum over all waves along the layers, each followed from face to face.

    Returns ``(Ez, Er)`` at the radii ``r`` and the heights ``z`` below the upper face, up to one factor."""
    from scipy.special import j0, j1

    k = 2 * np.pi / lam
    q = (np.arange(int(1000 / height / k)) + 0.5) * k / 80
    fade = [np.sqrt((q * q - eps * k * k).astype(complex)) for eps, _ in layers]
    air = np.sqrt((q * q - k * k).astype(complex))
    air[q < k] = -1j * np.abs(air[q < k])                                   # a wave that leaves
    below = [air]                                                           # H' / (eps H) on each face
    for gamma, (eps, d) in zip(fade[::-1], layers[::-1]):
        own, turn = gamma / eps, np.tanh(gamma * d)
        below.insert(0, own * (below[0] + own * turn) / (own + below[0] * turn))
    strength = 2 * np.exp(-air * height) / (air + below[0])                 # of H on the upper face
    ez, er = np.zeros((2, len(r), len(z)), complex)
    waves, top = (j0(np.outer(r, q)) * q ** 3, j1(np.outer(r, q)) * q ** 2), 0.0
    for gamma, (eps, d), end in zip(fade, layers, below[1:]):
        own = gamma / eps

        def size(up):
            """H and H' / eps at ``up`` over the lower face, for 1 there."""
            c, s = np.cosh(gamma * up), np.sinh(gamma * up)
            return c + end / own * s, own * s + end * c

        for m in np.flatnonzero((z <= top) & (z > top - d)):
            h, slope = size(z[m] - top + d)
            ez[:, m] = waves[0] @ (strength * h / size(d)[0]) / eps
            er[:, m] = waves[1] @ (strength * slope / size(d)[0])
        strength, top = strength / size(d)[0], top - d
    return ez, er


def dipole_near_hyperbolic_metamaterial(out, fine: float = 1.0) -> dict:
    """"Dipole Near a Hyperbolic Metamaterial": a dipole that stands 25 nm above 30 pairs of 10 nm of silver
    and 15 nm of silica. The permittivity of the pile along and across its layers, from the means of D and E
    over each pair; at 0.48 um also where the field 0.5 um down is strongest, which goes along a cone.
    ``exact`` has the same of the field of :func:`under_a_dipole`.

    The page takes the fields on the faces alone, where D and E give the permittivity of very thin layers
    whatever the field is: -1.46 and 4.64 at 0.48 um, -8.05 and 3.86 at 0.75 um. In the means over whole pairs
    one sees that the waves here are not long against the layers."""
    started, values, exact, curves = time.time(), {}, {}, {}
    metal, pair, deep = 0.010, 0.025, 0.75
    flat = 0.005 / fine                         # a whole number for ``fine`` puts lines on each face
    x = _both((0, 2 * flat), (0.16, 4 * flat), (0.76, 1))
    z = _lines((-deep - 0.15, 2 * flat), (-deep - 0.02, flat), (0.05, 2 * flat), (0.45, 1))
    # waves in such a pile carry their power against their phase, and grow in a PML that it runs into
    absorb = em.BoundarySpec(z=em.Boundary.pml(), **{a: em.Boundary.absorber(num_layers=40) for a in "xy"})
    for lam in SILVER:
        (n, k), glass = SILVER[lam], SILICA[lam]
        silver, silica = em.medium_from_nk(n, k, C0 / lam), em.Medium(permittivity=glass ** 2)
        layers = [em.Structure(geometry=em.Box.from_bounds((-em.inf, -em.inf, -i * pair - low),
                                                           (em.inf, em.inf, -i * pair - high)), medium=m)
                  for i in range(30) for low, high, m in ((metal, 0, silver), (pair, metal, silica))]
        pulse = em.GaussianPulse(freq0=C0 / lam, fwidth=C0 / lam / 12)
        data, cells = _run(
            out, f"{1e3 * lam:g}nm", **_grid(x, x, z), run_time=1.25e-13, shutoff=1e-6, symmetry=(1, 1, 0),
            structures=layers, boundary_spec=absorb, subpixel=em.SubpixelSpec(metal=em.VolumetricAveraging()),
            sources=[em.PointDipole(center=(0, 0, 0.025), polarization="Ez", source_time=pulse)],
            monitors=[em.FieldMonitor(name="cut", center=(0, 0, -deep / 2), size=(1.2, 0, deep),
                                      fields=["Ex", "Ez"], freqs=[C0 / lam], colocate=False)])
        eps = (n + 1j * k) ** 2, glass ** 2

        def mean(ends, field):
            """D over E of 28 pairs, from samples that stand for the pieces between ``ends``."""
            # half of a piece may lie in either layer
            places = ends[:-1, None] + np.diff(ends)[:, None] * np.linspace(0, 1, 21)[1::2]
            d = field * np.where(np.mod(-places, pair) < metal, *eps).mean(1)
            number = np.minimum((-places.mean(1) / pair).astype(int), 29)
            e, d = (np.stack([(f * np.diff(ends))[:, number == i].sum(1) for i in range(1, 29)])
                    for f in (field, d))
            return float((np.vdot(e, d) / np.vdot(e, e)).real)

        pile = [(eps[0], metal), (eps[1], pair - metal)] * 30
        for i, (name, key) in enumerate((("across", "Ez"), ("along", "Ex"))):
            field = getattr(data["cut"], key).isel(y=0, f=0)
            inside = (field.z.values > -deep - 1e-6) & (field.z.values < 1e-6)
            r, at = np.abs(field.x.values), np.minimum(field.z.values[inside], 0)
            field = field.values[:, inside]
            true = under_a_dipole(pile, 0.025, lam, r, at)[i]
            ends = np.concatenate([[-deep], 0.5 * (at[1:] + at[:-1]), [0.0]])
            values[f"{name} at {lam:g} um"] = mean(ends, field)
            exact[f"{name} at {lam:g} um"] = mean(ends, true)
            if (lam, key) == (0.48, "Ez"):
                row = np.argmin(abs(at + 0.5175))                       # in the middle of a layer of silica
                for found, f in ((values, field), (exact, true)):
                    size = np.abs(f[:, row])
                    found["cone at 0.5 um, um"] = float(r[np.argmax(size)])
                    curves["ez" if found is values else "ez exact"] = size / size.max()
                curves["r"] = r
    return _result(out, "dipole_near_hyperbolic_metamaterial", fine, cells, started, values, exact, **curves)


# ------------------------------------------------------------------------------- an antenna of nanorods

def optical_yagi_uda_antenna(out, fine: float = 1.0) -> dict:
    """"Optical Yagi-Uda Antenna": five rods of aluminum of 20 nm of radius with round ends at 570 nm, one
    behind and three in front of the one whose end a dipole drives. The page has pictures of the far field."""
    started, lam, r, step = time.time(), 0.57, 0.020, 0.0025 / fine
    metal = em.medium_from_nk(*(lambda q: (q.real, q.imag))(np.sqrt(-38 + 10.9j)), C0 / lam)
    rods = [(-lam / 4.4, 0.200), (0.0, 0.160), *((0.1425 * n, 0.144) for n in (1, 2, 3))]
    parts = [em.Structure(geometry=em.GeometryGroup(geometries=[
        em.Cylinder(center=(x, 0, 0), radius=r, length=long - 2 * r, axis=1),
        *(em.Sphere(center=(x, s * (long / 2 - r), 0), radius=r) for s in (1, -1))]), medium=metal)
        for x, long in rods]
    x = _lines((-0.45, 0.008), (-0.16, step), (0.456, 0.008), (0.75, 1))
    y = _both((0, step), (0.11, 0.008), (0.40, 1))
    z = _both((0, step), (0.03, 0.008), (0.35, 1))
    record, faces = farfield.box("far", [C0 / lam], (-0.28, -0.22, -0.16), (0.58, 0.22, 0.16))
    data, cells = _run(
        out, "antenna", **_grid(x, y, z), run_time=2e-13, shutoff=1e-7, symmetry=(0, 0, 1), structures=parts,
        boundary_spec=OPEN,
        sources=[em.PointDipole(center=(0, -0.1, 0), polarization="Ey",
                                source_time=em.GaussianPulse(freq0=C0 / lam, fwidth=C0 / lam / 10))],
        monitors=faces)
    far = farfield.from_data(data, record)[0]
    surface = farfield.faces_of(data, record)[0]
    ahead, behind = (farfield.cut_field(surface, C0 / lam, phi) for phi in (0, np.pi))
    theta = np.degrees(np.concatenate([ahead[0], 2 * np.pi - behind[0][::-1]]))      # all around the y axis
    size = np.concatenate([np.hypot(*map(np.abs, half[1:]))[::way]
                           for half, way in ((ahead, 1), (behind, -1))])
    ahead, behind = (float(size[np.argmin(abs(theta - a))]) for a in (90, 270))
    return _result(out, "optical_yagi_uda_antenna", fine, cells, started, {
        "directivity, dBi": float(10 * np.log10(np.max(far.directivity))),
        "power behind over ahead": (behind / ahead) ** 2, "largest over ahead": float(size.max() / ahead)},
        theta=theta, field=size)


# ------------------------------------------------------------------------------- flat and periodic

def circular_polarization(out, fine: float = 1.0) -> dict:
    """"Reflection of a Circularly Polarized Plane Wave": a wave of 1 um that turns to the right, from air
    onto an index of 1.5, and the power that returns and goes on turning to either side. Both linear waves are
    sent at once; at normal incidence they are the same wave, which tells how their signs are counted."""
    started, lam, index = time.time(), 1.0, 1.5
    f, step, wide = C0 / lam, lam / 40 / fine, 0.3
    glass = em.Structure(geometry=em.Box.from_bounds((-em.inf, -em.inf, -9), (em.inf, em.inf, 0)),
                         medium=em.Medium(permittivity=index ** 2))
    z, values, exact, sign = _lines((-1.5, step), (2.0, 1)), {}, {}, {}
    brewster = float(np.degrees(np.arctan(index)))
    for angle in (0.0, 20.0, 45.0, brewster, 70.0, 80.0):
        a = np.radians(angle)
        source = em.PlaneWave(center=(0, 0, 1.2), size=(em.inf, em.inf, 0), direction="-", angle_theta=a,
                              pol_angle=np.pi / 4, source_time=em.GaussianPulse(freq0=f, fwidth=f / 60))
        bloch = em.Boundary.bloch_from_source(source, wide, 0) if angle else em.Boundary.periodic()
        x = np.linspace(-wide / 2, wide / 2, round(wide / step) + 1)
        data, cells = _run(
            out, f"{angle:.0f}deg", **_grid(x, x, z), run_time=1.5e-12, shutoff=1e-9, structures=[glass],
            sources=[source], boundary_spec=em.BoundarySpec(
                x=bloch, y=em.Boundary.periodic(), z=em.Boundary.pml(num_layers=40)),
            monitors=[em.DiffractionMonitor(name=n, center=(0, 0, at), size=(em.inf, em.inf, 0), freqs=[f],
                                            normal_dir=way)
                      for n, at, way in (("back", 1.6, "+"), ("on", -1.0, "-"))])
        b = np.arcsin(np.sin(a) / index)
        c, d = np.cos(a), np.cos(b)
        power = 2 * np.sqrt(index * c * d)                                  # for amplitudes that count power
        fresnel = {"back": [(c - index * d) / (c + index * d), (index * c - d) / (index * c + d)],
                   "on": [power / (c + index * d), power / (d + index * c)]}
        for side, (rs, rp) in fresnel.items():
            amps = data[side].amps.sel(orders_x=0, orders_y=0).isel(f=0)
            s, p = (complex(amps.sel(polarization=q)) * np.sqrt(2) for q in "sp")
            sign.setdefault(side, (rp / rs) * s / p)
            for turn, way in (("right", 1), ("left", -1)):
                key = f"{turn} {side} at {angle:.0f} deg"
                values[key] = float(abs(s + way * sign[side] * p) ** 2 / 4)
                exact[key] = float((rs + way * rp) ** 2 / 4)
    return _result(out, "circular_polarization", fine, cells, started, values, exact)


def hexagonal_plasmonic_color_filter(out, fine: float = 1.0) -> dict:
    """"Hexagonal Plasmonic Color Filter": holes of 100 nm of radius, 420 nm apart, in 150 nm of aluminum on
    quartz that also fills them, under 160 nm of glass, in light from above. The cell is the rectangle of the
    page with two holes."""
    started, pitch, film, cover, r, step = time.time(), 0.42, 0.15, 0.16, 0.1, 0.006 / fine
    lam = np.arange(0.555, 0.5951, 0.002)
    f0 = C0 / 0.575
    aluminum = em.medium_from_nk(1.05297, 6.66193, f0)          # within 1 % of the page's table over the band
    quartz, glass = em.Medium(permittivity=1.5448 ** 2), em.Medium(permittivity=1.39 ** 2)

    def layer(low, high, medium):
        return em.Structure(geometry=em.Box.from_bounds((-em.inf, -em.inf, low), (em.inf, em.inf, high)),
                            medium=medium)

    half = (pitch * np.sqrt(3) / 2, pitch / 2)
    places = [(0, 0), *((i * half[0], j * half[1]) for i in (1, -1) for j in (1, -1))]
    holes = [em.Structure(geometry=em.Cylinder(center=(*at, film / 2), radius=r, length=film, axis=2),
                          medium=quartz) for at in places]
    x, y = (np.linspace(-h, h, 2 * round(h / step) + 1) for h in half)
    z = _lines((-0.9, 2 * step), (-0.1, step), (0, step), (film, step), (film + cover, step),
               (film + cover + 0.05, 2 * step), (1.3, 1))
    flat = (em.inf, em.inf, 0)
    data, cells = _run(
        out, "film", **_grid(x, y, z), run_time=4e-13, shutoff=1e-6, symmetry=(1, -1, 0),
        subpixel=em.SubpixelSpec(metal=em.VolumetricAveraging()),
        structures=[layer(-9, 0, quartz), layer(0, film, aluminum), layer(film, film + cover, glass),
                    *holes],
        sources=[em.PlaneWave(center=(0, 0, 0.9), size=flat, direction="-", pol_angle=np.pi / 2,
                              source_time=em.GaussianPulse(freq0=f0, fwidth=f0 / 12))],
        monitors=[em.FluxMonitor(name=n, center=(0, 0, at), size=flat, freqs=list(C0 / lam))
                  for n, at in (("back", 1.1), ("on", -0.7))] + [
            em.DiffractionMonitor(name="through", center=(0, 0, -0.7), size=flat, freqs=list(C0 / lam),
                                  normal_dir="-")],
        boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(),
                                      z=em.Boundary.pml()))
    back, on = (np.abs(data[n].flux.values) for n in ("back", "on"))
    zero = data["through"].power.sel(orders_x=0, orders_y=0).values
    values = {}
    for name, curve in (("taken", 1 - back - on), ("back", back), ("through", zero)):
        values |= {f"{name} at {w} nm": float(curve[np.argmin(abs(1e3 * lam - w))]) for w in (565, 575, 595)}
    return _result(out, "hexagonal_plasmonic_color_filter", fine, cells, started, values,
                   wavelength=lam, back=back, on=on, through=zero)


def metasurface_beam_deflector_optimization(out, fine: float = 1.0) -> dict:
    """"Designing a Metasurface Beam Deflector Using Shape Optimization": the share of the light of 1.55 um
    that six posts of silicon on glass send into the first order, and how far it grows when a search may
    change the radius of each post by a fifth and its place along the cell by 30 nm, as on the page. The
    slopes that the search follows are those of :mod:`openem.gradient`, two runs for all of them."""
    import pathlib

    from scipy.optimize import minimize

    from openem import gradient
    from openem.nb import backend

    started, f, tall, step = time.time(), C0 / 1.55, 1.0, 0.025 / fine
    backend.WORK_DIR = pathlib.Path(out) / "work"
    radii = np.array([0.09, 0.13, 0.15, 0.165, 0.18, 0.195])
    glass, silicon = em.Medium(permittivity=1.444 ** 2), em.Medium(permittivity=3.48 ** 2)
    ground = em.Structure(geometry=em.Box.from_bounds((-em.inf, -em.inf, -9), (em.inf, em.inf, 0)),
                          medium=glass)
    x, y = (np.linspace(-h, h, 2 * round(h / step) + 1) for h in (1.5, 0.25))
    flat = (em.inf, em.inf, 0)

    def design(change):
        posts = [em.Structure(medium=silicon, geometry=em.Cylinder(
            center=(0.5 * i - 1.25 + 0.03 * change[6 + i], 0, tall / 2), length=tall, axis=2,
            radius=float(r * (1 + 0.2 * change[i])))) for i, r in enumerate(radii)]
        return em.Simulation(
            **_grid(x, y, _lines((-1.2, step), (2.0, 1))), run_time=2e-12, shutoff=1e-6,
            structures=[ground, *posts], symmetry=(0, -1, 0),
            sources=[em.PlaneWave(center=(0, 0, -0.6), size=flat, direction="+", pol_angle=np.pi / 2,
                                  source_time=em.GaussianPulse(freq0=f, fwidth=f / 15))],
            monitors=[em.DiffractionMonitor(name="on", center=(0, 0, 1.7), size=flat, freqs=[f],
                                            normal_dir="+")],
            boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(),
                                          z=em.Boundary.pml(num_layers=20)))

    def lost(change):
        # slopes over 15 nm of place and of radius at most: those at a point ripple with the cells
        value, slope = gradient.value_and_gradient(
            design, change, lambda data: float(data["on"].power.sel(orders_x=1, orders_y=0).item()), step=0.5)
        found.append(value)
        return -value, -slope

    found = []
    best = minimize(lost, np.zeros(12), jac=True, method="L-BFGS-B", bounds=[(-1, 1)] * 12,
                    options={"maxfun": 25, "maxls": 5}).x
    return _result(out, "metasurface_beam_deflector_optimization", fine,
                   int(np.prod(design(best).grid.num_cells)), started, {
                       "deflected at the start": found[0], "deflected at the end": max(found),
                       "steps": len(found)}, change=best, found=found)


# ------------------------------------------------------------------------------- a ring beside a guide

def optical_ring_resonator_3d(out, fine: float = 1.0) -> dict:
    """"Optical Ring Resonator Notch Filter 3D": a guide of 310 nm x 372 nm with an index of 2.5 in 1.5 beside
    a ring of 9.61 um, 713 nm from middle to middle, and the light with its field across the plane that
    passes."""
    started, wide, high, radius, away = time.time(), 0.31, 0.372, 9.61, 0.713
    step = wide / 8 / fine
    lam = np.arange(1.55, 1.5701, 0.0005)
    core, clad = em.Medium(permittivity=6.25), em.Medium(permittivity=2.25)
    x = np.arange(-round(1.5 / step), round((away + 2 * radius + 1.5) / step) + 1) * step
    y = _both((0, step), (radius + 1.5, 1))
    flat = high / 2 / round(5 * fine)
    z = _both((0, flat), (high / 2 + 7 * flat, 1.5 * step), (1.4, 1))

    def disk(r):
        return em.Cylinder(center=(away + radius, 0, 0), radius=r, length=high, axis=2)

    ring = em.ClipOperation(operation="difference", geometry_a=disk(radius + wide / 2),
                            geometry_b=disk(radius - wide / 2))
    f0 = C0 / 1.56
    across = {"size": (2.4, 0, 2.4)}
    spec = em.ModeSpec(num_modes=1, target_neff=2.0)
    data, cells = _run(
        out, "ring", **_grid(x, y, z), medium=clad, run_time=1.2e-11, shutoff=1e-5, symmetry=(0, 0, -1),
        structures=[em.Structure(geometry=em.Box(size=(wide, em.inf, high)), medium=core),
                    em.Structure(geometry=ring, medium=core)],
        sources=[em.ModeSource(center=(0, -radius - 0.7, 0), direction="+", mode_spec=spec, mode_index=0,
                               source_time=em.GaussianPulse(freq0=f0, fwidth=f0 / 40), **across)],
        monitors=[em.ModeMonitor(name=n, center=(0, at, 0), freqs=list(C0 / lam), mode_spec=spec, **across)
                  for n, at in (("in", -radius - 0.3), ("out", radius + 0.7))],
        boundary_spec=OPEN)
    sent, passed = (data[n].amps.sel(direction="+").values[:, 0] for n in ("in", "out"))
    share = np.abs(passed / sent) ** 2
    values = {f"passed at {w:g} um": float(share[np.argmin(abs(lam - w))])
              for w in (1.55, 1.556, 1.56, 1.562, 1.57)}
    return _result(out, "optical_ring_resonator_3d", fine, cells, started, {
        **values, "smallest": float(share.min()), "at, um": float(lam[share.argmin()])},
        wavelength=lam, passed=share)


# ------------------------------------------------------------------------------- a laser of layers

def vertical_cavity_surface_emitting_laser(out, fine: float = 1.0) -> dict:
    """"Threshold Gain Calculations for Vertical-Cavity Surface-Emitting Lasers": mirrors of 24 and 29 pairs
    of layers around a cavity with a quantum well of 5 nm, and a window of 4 um of radius in a layer of oxide.
    The page keeps its dimensions in a file; those here are of the benchmark that it cites, and they put the
    upper mirror at the height that it prints, 4.8312 um.

    The gain at which the field neither grows nor decays is found without any gain: the rate of the decay goes
    in a straight line with the gain of the well, and two runs give it, one without and one with a loss. The
    wavelength comes out too long by what the same lines of the grid do to a wave straight up, which has an
    exact solution: 7.34, 3.11 and 1.77 nm with ``fine`` 0.5, 0.75 and 1."""
    started, f0, loss = time.time(), C0 / 0.98035, 1000.0                   # 1/cm
    low, high, half, t = 0.06949, 0.07963, 0.13649, 0.005
    gallium, mixed, arsenide, oxide = (em.Medium(permittivity=n ** 2) for n in (3.53, 3.08, 2.95, 1.60))
    window, edge = 4.0, 0.01593
    sheets = [*[(mixed, high), (gallium, low)] * 29, (mixed, high), (gallium, half), (gallium, t),
              (gallium, half), (mixed, high / 2 - edge / 2), (arsenide, edge), (mixed, high / 2 - edge / 2),
              (gallium, low), *[(mixed, high), (gallium, low)] * 24]
    ends = np.concatenate([[0.0], np.cumsum([h for _, h in sheets])])
    well = float(ends[59] + half + t / 2)
    # as many cells in both layers of a pair, else the mirrors change, and one in the well. Its faces must lie
    # on lines: the mean over a cell counts a thin layer in its middle half as much again
    z = np.concatenate([_lines((-0.5, 0.02), (0, 1)), *(
        np.linspace(a, b, max(1, 2 * round((b - a) * m.permittivity ** 0.5 / 0.07 * fine)) + 1)[1:]
        for (m, _), a, b in zip(sheets, ends, ends[1:])), ends[-1] + np.linspace(0, 0.5, 21)[1:]])
    x = _both((0, 0.08 / fine), (6.4, 1))

    def layer(a, b, medium):
        return em.Structure(geometry=em.Box.from_bounds((-em.inf, -em.inf, a), (em.inf, em.inf, b)),
                            medium=medium)

    def disk(a, b, medium):
        return em.Structure(geometry=em.Cylinder(center=(0, 0, (a + b) / 2), radius=window, length=b - a,
                                                 axis=2), medium=medium)

    bodies = [layer(-9, 0, gallium)]
    for (medium, _), a, b in zip(sheets, ends, ends[1:]):
        bodies += [layer(a, b, oxide), disk(a, b, arsenide)] if medium is arsenide else [layer(a, b, medium)]
    bodies.append(layer(well - t / 2, well + t / 2, em.medium_from_nk(3.53, 0.01, f0)))
    taking = em.medium_from_nk(3.53, 1e-4 * loss * 0.98035 / (4 * np.pi), f0)
    waves, rates, curves = [], [], {}
    for name, medium in (("clear", gallium), ("lossy", taking)):
        data, cells = _run(
            out, name, **_grid(x, x, z), run_time=5e-12, shutoff=0, symmetry=(-1, 1, 0), boundary_spec=OPEN,
            structures=[*bodies, disk(well - t / 2, well + t / 2, medium)],
            sources=[em.PointDipole(center=(0, 0, well), polarization="Ex",
                                    source_time=em.GaussianPulse(freq0=f0 - 1e12, fwidth=1.2e12))],
            monitors=[em.FieldTimeMonitor(name=f"{r}", center=(r, 0, well), size=(0, 0, 0), fields=["Ex"],
                                          interval=8, start=2e-12) for r in (0, 1, 2)])
        signals = [data[f"{r}"].Ex for r in (0, 1, 2)]
        found = resonance.find(signals[0].t.values, [s.values.ravel() for s in signals],
                               (f0 - 12e12, f0 + 4e12))
        # light that is not held decays fast; of what rings on, the mode without a node is the lowest
        size = np.abs(found.amplitude).max(0)
        held = (found.q > 2000) & (found.error < 1e-5)
        i = np.flatnonzero(held & (size > 0.01 * size[held].max(initial=0)))[0]
        waves.append(float(1e3 * C0 / found.freq[i]))
        rates.append(float(np.pi * found.freq[i] / found.q[i]))
        curves |= {f"{k} {name}": v for k, v in (
            ("freq", found.freq), ("q", found.q), ("size", size), ("error", found.error))}
    return _result(out, "vertical_cavity_surface_emitting_laser", fine, cells, started, {
        "wavelength, nm": waves[0], "threshold gain, 1/cm": loss * rates[0] / (rates[1] - rates[0]),
        "Q without gain": 1e3 * np.pi * C0 / waves[0] / rates[0]}, **curves)


# ------------------------------------------------------------------------------- beams

def self_focusing(out, fine: float = 1.0) -> dict:
    """"Self-Focusing": a Gaussian beam of 1.064 um through glass whose index grows with the intensity, two
    Rayleigh lengths to its waist and two beyond, and its radius at the end. The waist of the page is 100
    wavelengths, far too wide for this method. In the paraxial equation of the page, though, the radius over
    that of the waist depends only on the power over the critical one, so the beam here has a waist of 2
    wavelengths in the glass and the same powers.

    ``exact`` is a theorem of that equation: the mean square of the radius is a parabola along the beam, which
    the power bends, and here ``(w / w0)^2 = 5 - 3.2 P / Pc`` with ``Pc = lam^2 / (2 pi n gamma)``. So narrow
    a beam spreads more than that equation says. A sum of plane waves that go one way, each with its own phase
    and with the field along its direction, and of their third harmonic gives 242.9, 234.0, 220.3, 206.6,
    194.4 and 190.8 um for the six powers; with a waist of 4 wavelengths 183.1 um at 11 GW/cm^2."""
    started, lam, index = time.time(), 1.064, 1.52
    wave = lam / index
    waist = 2 * wave
    far = np.pi * waist ** 2 / wave
    # a beam spreads faster on a grid, by (k dz)^2 / 6 of the distance: the cells are short along it
    x = _both((0, wave / 8 / fine), (2.2 * np.sqrt(5) * waist, 1))
    z = _lines((-2 * far - 0.6, wave / 28 / fine), (2 * far + 0.6, 1))
    # So narrow a beam is so strong that its third harmonic counts if it keeps in step with the beam. In this
    # glass, with a resonance at four times the frequency, it does not: its index is 1.88 there.
    critical = lam ** 2 / (2 * np.pi * index)                               # times 1 W over gamma
    f0, ramp = C0 / lam, 2e-14
    there = 4 * far * index / C0 + 6 * ramp
    t = np.linspace(0, 1, 401) * (there + 8 * ramp)
    steady = em.CustomSourceTime.from_values(f0, 0.3 / ramp, 0.5 + 0.5 * np.tanh((t - 3 * ramp) / ramp),
                                             t[1], offset=0.0)
    values, exact, curves = {}, {}, {}
    # of the page: 4e-16 cm^2/W, a peak intensity in GW/cm^2, a waist of 106.4 um
    for peak in (0, 2, 5, 8, 11, 14):
        share = np.pi / 2 * (106.4e-4) ** 2 * peak * 1e9 * 2 * np.pi * index * 4e-16 / (1.064e-4) ** 2
        glass = em.Lorentz(eps_inf=index ** 2 - 16 / 15, coeffs=[(1.0, 4 * f0, 0.0)],
                           nonlinear_spec=em.NonlinearSpec(models=[em.KerrNonlinearity(
                               n2=share * critical, n0=index)]) if peak else None)
        data, cells = _run(
            out, f"{peak}", **_grid(x, x, z), run_time=t[-1], shutoff=0, symmetry=(-1, 1, 0), medium=glass,
            boundary_spec=OPEN, sources=[em.GaussianBeam(
                center=(0, 0, -2 * far), size=(em.inf, em.inf, 0), direction="+", waist_radius=waist,
                waist_distance=-2 * far, source_time=steady)],
            monitors=[em.FieldMonitor(name="end", center=(0, 0, 2 * far), size=(em.inf, em.inf, 0),
                                      freqs=[f0], apodization=em.ApodizationSpec(start=there, width=ramp))])
        a, b = data["end"].Ex.x.values, data["end"].Ex.y.values
        ex, ey, hx, hy = (getattr(data["end"], n).values[:, :, 0, 0] for n in ("Ex", "Ey", "Hx", "Hy"))
        power = np.real(ex * np.conj(hy) - ey * np.conj(hx))
        weight = power * np.gradient(a)[:, None] * np.gradient(b)[None, :]
        spread = float(np.sum(weight * (a[:, None] ** 2 + b[None, :] ** 2)) / np.sum(weight))
        curves |= {"x": a, "y": b, f"along x at {peak}": power[:, b.size // 2],
                   f"along y at {peak}": power[a.size // 2]}
        name = f"radius at {peak} GW/cm2, um"
        values[name] = 106.4 * np.sqrt(2 * spread) / waist
        exact[name] = 106.4 * np.sqrt(5 - 3.2 * share)
    return _result(out, "self_focusing", fine, cells, started, values, exact, **curves)


def orbital_angular_momentum(out, fine: float = 1.0) -> dict:
    """"Orbital Angular Momentum Beam": the Laguerre-Gaussian beam with no ring and one turn of
    its phase, 10 um wide at 1 um, over 3 um. The page has pictures of the field of the formula, which
    ``exact`` holds: its size and the turns of the phase around the axis and along it."""
    started, lam, waist = time.time(), 1.0, 10.0
    far, k = np.pi * waist ** 2 / lam, 2 * np.pi / lam
    step = lam / 30 / fine
    x = _both((0, 0.4 / fine), (30, 1))
    z = _lines((-0.5, step), (3.5, 1))

    def beam(a, b, c):
        r2, wide = a ** 2 + b ** 2, waist * np.sqrt(1 + (c / far) ** 2)
        return (waist / wide * np.sqrt(2) * (a + 1j * b) / wide * np.exp(-r2 / wide ** 2)
                * np.exp(1j * k * c + 1j * k * r2 * c / (2 * (c ** 2 + far ** 2)) - 2j * np.arctan(c / far)))

    at = np.linspace(-32, 32, 161)
    plane = beam(*np.meshgrid(at, at, indexing="ij"), 0.0)[..., None, None]
    coords = {"x": at, "y": at, "z": [0.0], "f": [C0 / lam]}
    data, cells = _run(
        out, "beam", **_grid(x, x, z), run_time=6e-14, shutoff=1e-8, boundary_spec=OPEN,
        sources=[em.CustomFieldSource(
            center=(0, 0, 0), size=(60, 60, 0),
            source_time=em.GaussianPulse(freq0=C0 / lam, fwidth=C0 / lam / 8),
            field_dataset=em.FieldDataset(Ey=em.ScalarFieldDataArray(plane, coords=coords),
                                          Hx=em.ScalarFieldDataArray(-plane / ETA0, coords=coords)))],
        monitors=[em.FieldMonitor(name=n, center=(0, 0, c), size=(50, 50, 0), freqs=[C0 / lam], fields=["Ey"])
                  for n, c in (("start", 0.5), ("quarter", 0.75), ("end", 3.0))])
    fields = {n: data[n].Ey.isel(z=0, f=0) for n in ("start", "quarter", "end")}
    a, b = (fields["end"][c].values for c in "xy")
    grid = np.meshgrid(a, b, indexing="ij")
    ours, told = fields["end"].values, beam(*grid, 3.0)
    ring = np.exp(1j * np.radians(np.arange(0, 361, 10)))
    around = np.array([complex(fields["end"].interp(x=7 * p.real, y=7 * p.imag)) for p in ring])
    turns = (np.vdot(fields["start"].values, fields["quarter"].values),
             np.vdot(beam(*grid, 0.5), beam(*grid, 0.75)))
    return _result(out, "orbital_angular_momentum", fine, cells, started, {
        "largest field": float(np.abs(ours).max()), "turns around the axis":
            float(np.sum(np.angle(around[1:] / around[:-1])) / (2 * np.pi)),
        "phase over a quarter wave, deg": float(np.degrees(np.angle(turns[0]))),
        "off the formula, rms": float(np.sqrt(np.sum(np.abs(ours - told * np.exp(1j * np.angle(np.vdot(
            told, ours)))) ** 2) / np.sum(np.abs(told) ** 2)))},
        {"largest field": float(np.abs(told).max()), "turns around the axis": 1.0,
         "phase over a quarter wave, deg": float(np.degrees(np.angle(turns[1]))),
         "off the formula, rms": 0.0})


# ------------------------------------------------------------------------------- on a substrate

def _power(faces) -> float:
    """The power that flows out of a box through its faces, W."""
    total = 0.0
    for face in faces:
        u, v = (farfield.trapezoid_weights(face[k], *ends) for k, ends in zip("uv", face["bounds"]))
        e, h = face["e"], face["h"]
        flow = np.real(e["u"] * np.conj(h["v"]) - e["v"] * np.conj(h["u"]))
        total += 0.5 * face["sign"] * float(u @ flow @ v)
    return total


def _lit(out, name, bodies, index, lam, tilt, turn, *, step, near, body, waist, symmetry) -> tuple:
    """What a body at the plane z = 0 sends out in a plane wave from above, with its electric field along the
    plane. ``index`` is that of the half space below, ``tilt`` and ``turn`` are the angles of incidence in
    degrees, ``near`` the half widths (x, y, low, high) of the region with cells of ``step``, ``body`` those
    of the box around the body. The wave is the middle of a beam with a wide ``waist`` that is aimed at the
    body, and what the body sends out is the difference of two runs, with and without it.

    Returns:
        ``(faces, strength, taken, cells)``: the fields that it sends out on the box, the electric field of
        the incoming wave (V/m), and the power that it absorbs (W)."""
    a, b = np.radians(tilt), np.radians(turn)
    wide, high = lam / index / 13, body[3] + 0.5 * lam
    half = [2.2 * waist / np.cos(a) + high * np.tan(a) * share for share in (np.cos(b), np.sin(b))]
    x, y = (_both((0, step), (n, 2 * step), (n + 4 * step, wide), (h, 1))
            for n, h in zip(near, half))
    z = _lines((-body[2] - 0.4 * lam, wide), (-near[2] - 4 * step, 2 * step), (-near[2], step), (0, step),
               (near[3], 2 * step), (near[3] + 4 * step, wide), (high + 0.3 * lam, 1))
    f = C0 / lam
    record, monitors = farfield.box("far", [f], (-body[0], -body[1], -body[2]), (body[0], body[1], body[3]))
    beam = em.GaussianBeam(
        center=(high * np.tan(a) * np.cos(b), high * np.tan(a) * np.sin(b), high), size=(em.inf, em.inf, 0),
        direction="-", angle_theta=a, angle_phi=b, pol_angle=np.pi / 2, waist_radius=waist,
        waist_distance=high / np.cos(a), source_time=em.GaussianPulse(freq0=f, fwidth=f / 10))
    found = []
    for kind, more in (("plane", lambda ground: [ground]), ("body", bodies)):
        ground = em.Structure(geometry=em.Box.from_bounds((-em.inf, -em.inf, -99 * lam), (em.inf, em.inf, 0)),
                              medium=em.Medium(permittivity=index ** 2))
        data, cells = _run(
            out, f"{name}_{kind}", **_grid(x, y, z), run_time=(60 + 2 * half[0] / lam) / f, shutoff=1e-7,
            symmetry=symmetry, structures=more(ground), sources=[beam], boundary_spec=OPEN,
            attrs={"openem": {"conformal": True}},
            monitors=[*monitors, em.FieldMonitor(name="middle", size=(0, 0, 0), freqs=[f])])
        found.append(farfield.faces_of(data, record)[0])
        if kind == "plane":
            middle = np.linalg.norm([getattr(data["middle"], k).values.item() for k in ("Ex", "Ey", "Ez")])
            strength = 1e6 * middle * (np.cos(a) + np.sqrt(index ** 2 - np.sin(a) ** 2)) / (2 * np.cos(a))
    sent = [{**one, **{k: {c: one[k][c] - two[k][c] for c in "uv"} for k in "eh"}}
            for two, one in zip(*found)]
    return sent, strength, _power(found[0]) - _power(found[1]), cells


def scatterer_on_substrate(out, fine: float = 1.0) -> dict:
    """"Scatterer on Substrate": gold, 0.41 um wide and 0.1 um high with round upper edges, on an index of
    1.5 at 500 nm, and the areas whose light it absorbs and scatters. The page has the shape only as a picture
    and the area that it covers, 1.59e-13 m^2, which this one has."""
    started, lam, r, flat = time.time(), 0.5, 0.1, 0.105
    gold = em.medium_from_nk(*(lambda q: (q.real, q.imag))(np.sqrt(-2.45 + 3.7j)), C0 / lam)
    corners = [(i * flat, j * flat) for i in (1, -1) for j in (1, -1)]
    body = em.Structure(medium=gold, geometry=em.GeometryGroup(geometries=[
        em.Box(size=(2 * flat, 2 * flat, 2 * r)), *(em.Sphere(center=(*at, 0), radius=r) for at in corners),
        *(em.Cylinder(center=(s * flat, 0, 0), radius=r, length=2 * flat, axis=1) for s in (1, -1)),
        *(em.Cylinder(center=(0, s * flat, 0), radius=r, length=2 * flat, axis=0) for s in (1, -1))]))
    values = {}
    for tilt, turn in ((0, 0), (30, 0), (30, 45), (45, 45)):
        sent, strength, taken, cells = _lit(
            out, f"{tilt}_{turn}", lambda ground: [body, ground], 1.5, lam, tilt, turn, step=0.008 / fine,
            near=(0.216, 0.216, 0.016, 0.112), body=(0.27, 0.27, 0.07, 0.17), waist=2.0,
            symmetry=(0, 0, 0) if turn else (1 if tilt == 0 else 0, -1, 0))
        light = strength ** 2 / (2 * ETA0)
        values |= {f"absorbed at {tilt} and {turn} deg, 1e-14 m2": 1e14 * taken / light,
                   f"scattered at {tilt} and {turn} deg, 1e-14 m2": 1e14 * _power(sent) / light}
    return _result(out, "scatterer_on_substrate", fine, cells, started, values)


def embedded_scatterer_on_substrate(out, fine: float = 1.0, index: float = 1.7) -> dict:
    """"Embedded Scatterer on a Substrate": a perfectly conducting ball of 3 cm of radius, one half of it in
    an ``index`` of 1.7, at 2.3 GHz, and the far field in the plane of incidence, for the strength of the wave
    of the page, which brings 1 W to a cell of 1.5 wavelengths. With an ``index`` of 1 the ball stands in
    air, where the sum of spherical waves says what it sends up and down."""
    started, r = time.time(), 30e3
    lam = C0 / 2.3e9
    ball = em.Structure(geometry=em.Sphere(radius=r), medium=em.PECMedium())
    critical = np.arcsin(1 / index)
    theta = np.radians(np.arange(0, 181.0))
    values, curves = {}, {"theta": np.degrees(theta)}
    for tilt in (0, 30, 45):
        sent, strength, _, cells = _lit(
            out, f"{tilt}", lambda ground: [ground, ball], index, lam, tilt, 0, step=1.5e3 / fine,
            near=(33e3, 33e3, 33e3, 33e3), body=(42e3, 42e3, 42e3, 42e3), waist=3 * lam,
            symmetry=(1 if tilt == 0 else 0, -1, 0))
        wave = np.sqrt(2 * ETA0 / np.cos(np.radians(tilt))) / (1.5e-6 * lam)
        for side, turn in (("on", 0.0), ("back", np.pi)):
            # the wave travels towards negative x
            field = farfield.over_substrate(sent, 2.3e9, theta, np.full(theta.size, np.pi - turn), 1.0, index)
            curves[f"{side}_{tilt}"] = wave / strength * np.hypot(*map(np.abs, field))
        edge = farfield.over_substrate(sent, 2.3e9, np.full(2, np.pi - critical), np.array([np.pi, 0]), 1.0,
                                       index)
        edge = wave / strength * np.hypot(*map(np.abs, edge))
        values |= {f"up at {tilt} deg, V/m": float(curves[f"on_{tilt}"][0]),
                   f"down at {tilt} deg, V/m": float(curves[f"on_{tilt}"][-1]),
                   f"critical ahead at {tilt} deg, V/m": float(edge[0]),
                   f"critical behind at {tilt} deg, V/m": float(edge[1])}
    return _result(out, "embedded_scatterer_on_substrate", fine, cells, started, values, **curves)


# ------------------------------------------------------------------------------- a flat lens

#: The rings of the lens of the page after its optimization, (from, to) in um of radius, layer by layer of
#: 80 nm from below, read off its figures 2 and 3 to 5 nm.
RINGS = [[(1.09, 1.275)],
         [(0.195, 0.255), (0.385, 0.415), (1.09, 1.375), (2.02, 2.085)],
         [(0.175, 0.605), (1.09, 1.43), (1.81, 2.18)],
         [(0.175, 0.73), (0.77, 0.885), (1.09, 1.605), (1.81, 2.32), (2.405, 2.5)],
         [(0, 0.925), (1.01, 1.755), (1.81, 2.32), (2.405, 2.5)],
         [(0, 2.5)]]


def metalens_topology_optimization(out, fine: float = 1.0) -> dict:
    """"Topology Optimization of a Metalens": rings with an index of 2.4 in five layers under a plate of
    100 nm, which focus a Gaussian beam with a waist of 1.25 um. The optimization is not done; the rings are
    those that the page ends with. The page sends a wave that turns, of strength 1 along each direction, and
    plots the strength at a point on the axis, which is that of a wave along x times the root of 2."""
    started, step = time.time(), 0.02 / fine
    lens = em.Medium(permittivity=2.4 ** 2)
    rings = []
    for n, layer in enumerate(RINGS):
        low, high = 0.08 * n, 0.08 * n + (0.08 if n < 5 else 0.1)
        for inner, outer in layer:
            body, hole = (em.Cylinder(center=(0, 0, (low + high) / 2), length=high - low, axis=2, radius=r)
                          for r in (outer, max(inner, 1e-3)))
            rings.append(em.Structure(medium=lens, geometry=body if inner == 0 else em.ClipOperation(
                operation="difference", geometry_a=body, geometry_b=hole)))
    x = _both((0, step), (2.6, 1.5 * step), (3.2, 1))
    z = _lines((-0.5, 1.5 * step), (-0.02, step), (0.52, 1.5 * step), (2.8, 1))
    waves = np.linspace(0.5, 0.6, 41)
    low, high = C0 / 0.6, C0 / 0.5
    axis = {}
    for name, bodies in (("empty", []), ("lens", rings)):
        data, cells = _run(
            out, name, **_grid(x, x, z), run_time=6e-13, shutoff=1e-6, symmetry=(-1, 1, 0), structures=bodies,
            boundary_spec=OPEN, sources=[em.GaussianBeam(
                center=(0, 0, -0.25), size=(em.inf, em.inf, 0), direction="+", waist_radius=1.25,
                waist_distance=-0.25, source_time=em.GaussianPulse(
                    freq0=(low + high) / 2, fwidth=(high - low) / 2))],
            monitors=[em.FieldMonitor(name="axis", size=(0, 0, em.inf), fields=["Ex"], freqs=C0 / waves)])
        axis[name] = data["axis"].Ex
    at = axis["lens"].z.values
    sent = [np.interp(0, at, size) for size in np.abs(axis["empty"].values[0, 0]).T]
    strong = np.sqrt(2) * np.abs(axis["lens"].values[0, 0]) / sent
    k = np.argmax(np.where(at > 0.6, strong[:, 20], 0))
    return _result(out, "metalens_topology_optimization", fine, cells, started, {
        "largest at 550 nm": float(strong[k, 20]), "its place, um": float(at[k]),
        **{f"there at {nm} nm": float(np.interp(nm / 1000, waves, strong[k]))
           for nm in (500, 513, 533, 577, 590)},
    }, z=at, wavelength=waves, strength=strong)


MEASURES = (cylinder_graphene_cloak, dipole_near_hyperbolic_metamaterial, optical_yagi_uda_antenna,
            circular_polarization, hexagonal_plasmonic_color_filter, metasurface_beam_deflector_optimization,
            optical_ring_resonator_3d, vertical_cavity_surface_emitting_laser, self_focusing,
            orbital_angular_momentum, scatterer_on_substrate, embedded_scatterer_on_substrate,
            metalens_topology_optimization)
