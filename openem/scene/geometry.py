# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""OpenEM's own subpixel-averaged permittivity for a ``td.Simulation``.

Tidy3D structures are turned into the shapes of :mod:`openem.mixing`, which works out, for every
field component, which media fill the averaging volume of each cell and how the interface is
oriented. Nothing here needs Flexcompute's add-on package.

The conventions are those of the reference solver, so that a result does not depend on which of
the two computed the permittivity: the averaging volume and the mixing rule of
:mod:`openem.mixing`; on a periodic or Bloch axis the volume on the first grid line continues at
the far end of the domain; and towards a PML that has ``extrude_structures`` set (the default for
PML and stable PML, not for the adiabatic absorber) the geometry is frozen two cells inside the
layer, so that the medium does not change along its normal.

What is averaged:

- boxes, spheres, cylinders along a coordinate axis, and polygon slabs with vertical or slanted
  side walls: exact volume fractions;
- every other geometry (triangle meshes, cones, transformed or clipped shapes): sampled through
  its ``inside`` function;
- a medium whose permittivity has a real part below 1 is a metal and is staircased, as the
  reference solver does by default; so is a perfect conductor. A cell that holds a metal next to
  anything else takes the medium at the position of the field component. The medium is judged at
  the frequency the permittivity is asked for, so a dispersive medium can be averaged at one
  frequency and staircased at another (below and above a resonance, say);
- a 2D material (``Medium2D``) is a sheet without thickness, so it has no volume to average.
  Tidy3D replaces it by a volume medium on a grid plane (``Simulation.volumetric_structures``),
  and the field components that lie on that plane take this medium, as in the reference solver.

Media that differ in nothing but their name are one medium.

A medium that varies in space is not handled: the caller gets a ``NotImplementedError`` whose
message mentions subpixel averaging, which makes the run fall back to staircasing.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from openem import mixing
from openem.scene.kinds import is_a, is_own, name_of
from openem.scene.poles import is_pec_like

if TYPE_CHECKING:
    import tidy3d as td

#: Bump when the averaging changes, so that mode profiles kept on disk are not reused.
VERSION = "native-6"

_LOCK = threading.Lock()
_MEDIA: OrderedDict = OrderedDict()          # key -> (media, medium index of every structure)
_MIXES: OrderedDict = OrderedDict()          # (key, axis, staircased media) -> Mix
_CACHE_SIZE = 3


def shapes_of(geometry) -> list:
    """The :mod:`openem.mixing` shapes a Tidy3D geometry is made of, in Tidy3D's length unit."""
    kind = name_of(geometry)
    if kind == "GeometryGroup":
        return [s for g in geometry.geometries for s in shapes_of(g)]
    if kind == "Box":
        lo, hi = geometry.bounds
        return [mixing.Box(lo, hi)]
    if kind == "Sphere":
        return [mixing.Sphere(geometry.center, geometry.radius)]
    if kind == "Cylinder" and geometry.sidewall_angle == 0:
        c, half = geometry.center[geometry.axis], 0.5 * geometry.length
        return [mixing.Cylinder(geometry.center, geometry.radius, geometry.axis, c - half,
                                c + half)]
    if kind == "PolySlab":
        return [_prism(geometry)]
    lo, hi = geometry.bounds
    return [mixing.Sampled(_inside(geometry), lo, hi)]


def _prism(slab) -> mixing.Prism | mixing.SlantedPrism:
    """The shape of a ``td.PolySlab``. Its polygons are taken after the slab's own dilation."""
    lo_w, hi_w = slab.slab_bounds
    if slab.sidewall_angle == 0 or lo_w == hi_w:
        # the outline with its arcs, if it has any, drawn as short edges
        outline = slab.reference_polygon if is_own(slab) else slab._discretized_reference_polygon
        return mixing.Prism(np.asarray(outline), slab.axis, lo_w, hi_w)
    return mixing.SlantedPrism(np.asarray(slab.base_polygon), np.asarray(slab.top_polygon),
                               slab.axis, lo_w, hi_w)


#: What the operations of a ``ClipOperation`` make of being inside either shape.
_COMBINE = {"union": np.logical_or, "intersection": np.logical_and,
            "difference": lambda a, b: a & ~b, "symmetric_difference": np.logical_xor}


def _inside(geometry):
    """``inside(x, y, z)`` of a geometry, for points in any arrangement.

    Tidy3D's own function takes them for every geometry but a polygon slab with slanted walls,
    which it handles for a mesh of points only. A geometry made of others is therefore taken
    apart here, so that such a slab in it is looked at by :class:`openem.mixing.SlantedPrism`.
    """
    kind = name_of(geometry)
    if kind == "PolySlab" and geometry.sidewall_angle != 0:
        return _prism(geometry).inside
    if kind == "ClipOperation":
        first, second = _inside(geometry.geometry_a), _inside(geometry.geometry_b)
        return lambda x, y, z: _COMBINE[geometry.operation](first(x, y, z), second(x, y, z))
    if kind == "Transformed":
        base, back = _inside(geometry.geometry), np.asarray(geometry.inverse)

        def moved(x, y, z):
            pts = back @ np.stack([np.ravel(x), np.ravel(y), np.ravel(z), np.ones(np.size(x))])
            return base(*pts[:3]).reshape(np.shape(x))
        return moved
    if kind == "GeometryArray":
        return _inside(geometry._geometry_group)
    if kind == "GeometryGroup":
        parts = [_inside(g) for g in geometry.geometries]
        return lambda x, y, z: np.any([part(x, y, z) for part in parts], axis=0)
    return geometry.inside


def _staircase_all(sim: td.Simulation) -> bool:
    """Whether ``sim.subpixel`` asks for no averaging of dielectrics; refuses what is not
    offered."""
    spec = sim.subpixel
    if spec is True:
        return False
    dielectric = type(spec.dielectric).__name__
    metal = type(spec.metal).__name__
    if metal != "Staircasing":
        raise NotImplementedError(
            f"OpenEM's own subpixel averaging staircases metals; metal={metal} is not offered")
    if dielectric not in ("PolarizedAveraging", "Staircasing"):
        raise NotImplementedError(
            "OpenEM's own subpixel averaging offers PolarizedAveraging and Staircasing for "
            f"dielectrics; dielectric={dielectric} is not offered")
    return dielectric == "Staircasing"


def _is_metal(medium, axis: int, freq: float | None) -> bool:
    """Whether ``medium`` is staircased as a metal when the permittivity is asked for at ``freq``
    (None: at infinite frequency)."""
    return is_pec_like(medium) or bool(np.real(medium.eps_comp(axis, axis, freq)) < 1.0)


def _is_sheet(medium) -> bool:
    """Whether ``medium`` is the volume medium Tidy3D puts in place of a 2D material. Its
    structure has no thickness, so averaging over volumes would drop it without a word; it is
    staircased instead, which gives it to the field components that lie on the sheet."""
    return is_a(medium, "AnisotropicMediumFromMedium2D")


def _media(sim: td.Simulation) -> tuple[list, list[int]]:
    """``(media, index)``: the media in index order with the background first, and the index of
    the medium of every volumetric structure.

    Media that differ in nothing but their name share one index: the permittivity must not depend
    on how the materials are named, not even in the last bit. The background keeps index 0 to
    itself.
    """
    media, unnamed, index = [sim.medium], [None], []
    seen: dict[int, int] = {}
    for st in sim.volumetric_structures:
        med = st.medium
        if not med.is_spatially_uniform:
            raise NotImplementedError(
                "OpenEM's own subpixel averaging does not handle a medium that varies in space "
                f"({type(med).__name__})")
        m = seen.get(id(med))
        if m is None:
            bare = med if med.name is None else med.updated_copy(name=None)
            m = next((i for i in range(1, len(media)) if unnamed[i] == bare), None)
            if m is None:
                media.append(med)
                unnamed.append(bare)
                m = len(media) - 1
            seen[id(med)] = m
        index.append(m)
    return media, index


#: How many cells inside an absorbing layer that extrudes the structures their cross-section is
#: taken.
CLIPPING_MARGIN = 2


def clip_lines(sim: td.Simulation) -> tuple:
    """Per axis ``(lo, hi)``: the grid lines beyond which structures are extruded into an
    absorbing layer, or None.

    A layer that has ``extrude_structures`` set gives every structure within two cells of it the
    cross-section it has two cells inside, all the way through the layer.
    """
    out = []
    for a, name in enumerate("xyz"):
        n_lines = np.asarray(getattr(sim.grid.boundaries, name)).size
        edge = sim.boundary_spec[name]
        pair = []
        for side, bnd in enumerate((edge.minus, edge.plus)):
            n = int(sim.num_pml_layers[a][side])
            if n > 0 and getattr(bnd, "extrude_structures", False):
                pair.append(n + CLIPPING_MARGIN if side == 0 else n_lines - 1 - n - CLIPPING_MARGIN)
            else:
                pair.append(None)
        out.append(tuple(pair))
    return tuple(out)


def _build(sim: td.Simulation, axis: int, index: list[int], stair: tuple) -> mixing.Mix:
    """The mix of one component. ``index`` is the medium index of every volumetric structure and
    ``stair`` says, per medium index, whether that medium is staircased."""
    layers = []
    for st, m in zip(sim.volumetric_structures, index):
        layers.extend(mixing.Layer(shape, m) for shape in shapes_of(st.geometry))
    edges = [np.asarray(getattr(sim.grid.boundaries, a), dtype=np.float64) for a in "xyz"]
    periodic = tuple(type(sim.boundary_spec[a].plus).__name__ in ("Periodic", "BlochBoundary")
                     for a in "xyz")
    lat = mixing.Lattice(edges, axis, periodic, clip_lines(sim))
    return mixing.mix(lat, layers, n_media=len(stair),
                      staircased=[m for m, flag in enumerate(stair) if flag])


def _kept(store: OrderedDict, slot, make):
    """The value kept under ``slot``, made on first use; the least recently used ones are
    dropped. Call with ``_LOCK`` held."""
    if slot in store:
        store.move_to_end(slot)
    else:
        store[slot] = make()
        while len(store) > _CACHE_SIZE:
            store.popitem(last=False)
    return store[slot]


def mix_of(sim: td.Simulation, coord_key: str, freq: float | None, key: str) -> tuple:
    """``(Mix, media)`` of one field component: which part of the volume of every cell each medium
    fills, and the media that its indices stand for.

    Args:
        coord_key: ``"Ex"``, ``"Ey"`` or ``"Ez"``.
        freq: the frequency at which a medium is judged to be a metal; None is infinite frequency.
        key: identifies the geometry, the grid and the media (not the frequency); the mix is kept
            in memory under it, and serves every frequency at which the same media are metals.
    """
    axis = "xyz".index(coord_key[1])
    stair_all = _staircase_all(sim)

    def build():
        m = _build(sim, axis, index, stair)
        if m.sampled:
            print(f"[openem] eps_{coord_key[1]}{coord_key[1]}: {m.cells.size} interface cells, "
                  f"{m.sampled} of them sampled")
        return m

    with _LOCK:
        media, index = _kept(_MEDIA, key, lambda: _media(sim))
        stair = tuple(stair_all or _is_metal(med, axis, freq) or _is_sheet(med) for med in media)
        return _kept(_MIXES, (key, axis, stair), build), media


def epsilon(sim: td.Simulation, coord_key: str, freq: float | None, key: str) -> np.ndarray:
    """Complex permittivity at the positions of one field component, ``(nx, ny, nz)``. The
    arguments are those of :func:`mix_of`; ``freq`` is also the frequency of the permittivity, and
    another one costs one evaluation only."""
    axis = "xyz".index(coord_key[1])
    mix, media = mix_of(sim, coord_key, freq, key)
    return mix.epsilon([complex(med.eps_comp(axis, axis, freq)) for med in media])
