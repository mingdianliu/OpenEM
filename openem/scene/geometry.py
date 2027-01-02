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
layer, so that the medium does not change along its normal. A lumped element stays as it is drawn there:
frozen, one within the last two cells would be gone, and one on the second line stand on every line of the
layer as well. What else ends or begins there :mod:`openem.scene.ends` names.

What is averaged:

- boxes, spheres, cylinders along a coordinate axis, and polygon slabs with vertical or slanted
  side walls: exact volume fractions;
- every other geometry (triangle meshes, cones, transformed or clipped shapes): sampled through
  its ``inside`` function;
- a medium whose permittivity has a real part below 1 is a metal and is staircased, as the
  reference solver does by default (``SubpixelSpec.metal`` can ask for the mean over the volume
  instead); a perfect conductor is staircased always. A cell that holds a metal next to
  anything else takes the medium at the position of the field component. The medium is judged at
  the frequency the permittivity is asked for, so a dispersive medium can be averaged at one
  frequency and staircased at another (below and above a resonance, say);
- a 2D material (``Medium2D``) is a sheet without thickness, so it has no volume to average.
  Tidy3D replaces it by a volume medium on a grid plane (``Simulation.volumetric_structures``),
  and the field components that lie on that plane take this medium, as in the reference solver.

Media that differ in nothing but their name are one medium.

A medium that varies in space (``CustomMedium`` and its like) has in every cell the value at the
position of the field component, or at the nearest position within the bounds of its structures. At
its surface it is averaged with that value when its ``subpixel`` flag is set, and staircased when
it is not, which is Tidy3D's default; the surfaces between the other media are averaged either way.

A staircased body holds the field components that lie on its flat faces, within a rounding error
(:data:`openem.mixing.ON_FACE`); where two bodies touch there, the later one in the list has them.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from openem import mixing, slanted
from openem.em.triangles import TriangleMesh
from openem.facets import Facets
from openem.scene import balls
from openem.scene.kinds import is_a, is_own, name_of, pinned_grid
from openem.scene.poles import is_pec_like
from openem.scene.unread import note

if TYPE_CHECKING:
    import tidy3d as td

#: Bump when the averaging changes, so that mode profiles kept on disk are not reused.
VERSION = "native-15"

#: The name of a structure that stands for a lumped element starts with this.
ELEMENT = "__openem_element_"

_LOCK = threading.Lock()
_MEDIA: OrderedDict = OrderedDict()          # key -> (media, medium index of every structure)
_MIXES: OrderedDict = OrderedDict()          # (key, axis, how each medium is averaged) -> Mix
_MIXES_OF_H: OrderedDict = OrderedDict()     # (key, axis, way) -> Mix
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
    surface = surface_of(geometry)
    if surface is not None:
        return [Facets(surface)]
    lo, hi = geometry.bounds
    return [mixing.Sampled(_inside(geometry), lo, hi, _inside(geometry, faces=True))]


def surface_of(geometry):
    """The closed surface of a ``TriangleMesh``, also of a moved or mirrored one, as OpenEM's own. None
    for another geometry, and for a surface with holes, which Tidy3D's function decides point by point."""
    if name_of(geometry) == "Transformed":
        mesh, by = surface_of(geometry.geometry), np.asarray(geometry.transform, dtype=np.float64)
        if mesh is None:
            return None
        points, which = np.unique(mesh.triangles.reshape(-1, 3), axis=0, return_inverse=True)
        return TriangleMesh.from_vertices_faces(points @ by[:3, :3].T + by[:3, 3], which.reshape(-1, 3))
    if name_of(geometry) != "TriangleMesh":
        return None
    if is_own(geometry):
        return geometry
    try:
        return TriangleMesh(triangles=np.asarray(geometry.triangles, dtype=np.float64))
    except ValueError:
        return None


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


def _inside(geometry, faces: bool = False):
    """``inside(x, y, z)`` of a geometry, for points in any arrangement.

    Tidy3D's own function takes them for every geometry but a polygon slab with slanted walls,
    which it handles for a mesh of points only. A geometry made of others is therefore taken
    apart here, so that such a slab in it is looked at by :class:`openem.mixing.SlantedPrism`.
    With ``faces`` its boxes, cylinders and slabs hold the points on their flat faces as they do on
    their own (``holds`` in :mod:`openem.mixing`); Tidy3D's function decides those by the last bit.
    """
    kind = name_of(geometry)
    if kind == "PolySlab" and geometry.sidewall_angle != 0:
        return _prism(geometry).holds if faces else _prism(geometry).inside
    surface = surface_of(geometry)
    if surface is not None:
        return surface.inside if faces else surface.encloses
    if kind == "ClipOperation":
        first, second = _inside(geometry.geometry_a, faces), _inside(geometry.geometry_b, faces)
        return lambda x, y, z: _COMBINE[geometry.operation](first(x, y, z), second(x, y, z))
    if kind == "Transformed":
        base, back = _inside(geometry.geometry, faces), np.asarray(geometry.inverse)

        def moved(x, y, z):
            pts = back @ np.stack([np.ravel(x), np.ravel(y), np.ravel(z), np.ones(np.size(x))])
            return base(*pts[:3]).reshape(np.shape(x))
        return moved
    if kind == "GeometryArray":
        return _inside(geometry._geometry_group, faces)
    if balls.many(geometry):
        return balls.inside(geometry)
    if kind == "GeometryGroup":
        parts = [_inside(g, faces) for g in geometry.geometries]
        return lambda x, y, z: np.any([part(x, y, z) for part in parts], axis=0)
    if faces and (kind == "Box" or kind in ("Cylinder", "PolySlab") and geometry.sidewall_angle == 0):
        return shapes_of(geometry)[0].holds
    return geometry.inside


def _ways(sim: td.Simulation) -> tuple[int, int]:
    """How ``sim.subpixel`` asks for dielectrics and for metals to be averaged, as the constants of
    :mod:`openem.mixing`. ``ContourPathAveraging``, of which ``PolarizedAveraging`` is an
    approximation, is taken as that, with a remark."""
    spec = sim.subpixel
    if isinstance(spec, (bool, np.bool_)):
        return (mixing.POLARIZED if spec else mixing.STAIRCASED), mixing.STAIRCASED
    ways = []
    for part in (spec.dielectric, spec.metal):
        kind = type(part).__name__
        if kind == "VolumetricAveraging":
            ways.append(mixing.ALONG if getattr(part, "staircase_normal_component", True)
                        else mixing.VOLUMETRIC)
        else:
            ways.append(mixing.STAIRCASED if kind == "Staircasing" else mixing.POLARIZED)
        if kind == "ContourPathAveraging":
            note("SubpixelSpec.dielectric=ContourPathAveraging is taken as PolarizedAveraging")
    if ways[1] == mixing.POLARIZED:
        raise NotImplementedError(
            f"SubpixelSpec.metal={type(spec.metal).__name__}: the mean across the surface has no "
            "meaning for a permittivity below zero; take Staircasing or VolumetricAveraging")
    return tuple(ways)


def is_polarized(sim: td.Simulation) -> bool:
    """Whether ``sim.subpixel`` asks for dielectrics to be averaged by the direction of the field."""
    return _ways(sim)[0] == mixing.POLARIZED


def _is_metal(medium, axis: int, freq: float | None) -> bool:
    """Whether ``medium`` is averaged as a metal when the permittivity is asked for at ``freq``
    (None: at infinite frequency)."""
    return is_pec_like(medium) or bool(np.real(medium.eps_comp(axis, axis, freq)) < 1.0)


def _is_rough(medium) -> bool:
    """Whether ``medium`` is given by data over space and asks for no averaging at its surface.
    Only such media have the flag, and it holds as well when the data are the same everywhere."""
    return not getattr(medium, "subpixel", True)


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
    itself. Media that vary in space are not compared: each is a medium of its own.
    """
    media, unnamed, index = [sim.medium], [None], []
    seen: dict[int, int] = {}
    for st in sim.volumetric_structures:
        med = st.medium
        m = seen.get(id(med))
        if m is None:
            bare = m = None
            if med.is_spatially_uniform:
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


def of_elements(sim: td.Simulation) -> list[bool]:
    """Which of the volumetric structures stand for lumped elements: those with such a name, and the last
    ones, which are there because of the elements of ``sim``."""
    found = sim.volumetric_structures
    out = [str(st.name or "").startswith(ELEMENT) for st in found]
    if getattr(sim, "lumped_elements", ()):
        rest = sim.updated_copy(lumped_elements=(), grid_spec=pinned_grid(sim)).volumetric_structures
        out[len(rest):] = [True] * (len(found) - len(rest))
    return out


def _build(sim: td.Simulation, axis: int, index: list[int], ways: tuple, dual: bool = False) -> mixing.Mix:
    """The mix of one component of E, or of H with ``dual``. ``index`` is the medium index of every
    volumetric structure and ``ways`` says, per medium index, how that medium is averaged."""
    return mixing.mix(*_stack(sim, axis, index, dual), n_media=len(ways), ways=ways)


def _stack(sim: td.Simulation, axis: int, index: list[int], dual: bool = False) -> tuple:
    """``(lattice, layers)``: the averaging volumes of one component and the shapes to fill them."""
    layers = []
    for st, m, stays in zip(sim.volumetric_structures, index, of_elements(sim)):
        layers.extend(mixing.Layer(shape, m, stays) for shape in shapes_of(st.geometry))
    edges = [np.asarray(getattr(sim.grid.boundaries, a), dtype=np.float64) for a in "xyz"]
    periodic = tuple(type(sim.boundary_spec[a].plus).__name__ in ("Periodic", "BlochBoundary")
                     for a in "xyz")
    magnetic = tuple(type(sim.boundary_spec[a].minus).__name__ == "PMCBoundary" for a in "xyz")
    return mixing.Lattice(edges, axis, periodic, clip_lines(sim), magnetic, dual), layers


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
    of_dielectrics, of_metals = _ways(sim)

    def way(med) -> int:
        if of_dielectrics == mixing.STAIRCASED or _is_rough(med) or _is_sheet(med) or is_pec_like(med):
            return mixing.STAIRCASED
        return of_metals if _is_metal(med, axis, freq) else of_dielectrics

    def build():
        m = _build(sim, axis, index, ways)
        if m.sampled:
            print(f"[openem] eps_{coord_key[1]}{coord_key[1]}: {m.cells.size} interface cells, "
                  f"{m.sampled} of them sampled")
        return m

    with _LOCK:
        media, index = _kept(_MEDIA, key, lambda: _media(sim))
        ways = tuple(way(med) for med in media)
        return _kept(_MIXES, (key, axis, ways), build), media


def mix_of_h(sim: td.Simulation, axis: int, key: str) -> tuple:
    """``(Mix, media)`` of a component of H, for a permeability that differs from 1. Its rule of
    averaging is that of the permittivity with the normal and the tangential field in the same
    roles; conductors count like any other medium, for the caller to leave out."""
    way = _ways(sim)[0]
    if way not in (mixing.STAIRCASED, mixing.POLARIZED):
        raise NotImplementedError("a magnetic medium together with the volume averaging of SubpixelSpec is "
                                  "not supported yet: take subpixel=True or False")
    with _LOCK:
        media, index = _kept(_MEDIA, key, lambda: _media(sim))
        return _kept(_MIXES_OF_H, (key, axis, way),
                     lambda: _build(sim, axis, index, (way,) * len(media), dual=True)), media


def _is_simple(medium) -> bool:
    """Whether ``medium`` is a lossless dielectric, the same in every direction, at every place, time and
    frequency, and however strong the field is."""
    if is_pec_like(medium) or _is_rough(medium) or _is_sheet(medium) or not medium.is_spatially_uniform:
        return False
    if any(getattr(medium, name, None) is not None for name in ("modulation_spec", "nonlinear_spec")):
        return False
    eps = np.array([medium.eps_comp(a, a, f) for a in range(3) for f in (1e6, 1e14, None)])
    return name_of(medium) != "FullyAnisotropicMedium" and bool(np.all(eps == eps[0]) and eps[0].real > 0
                                                                and np.all(eps.imag == 0))


def rows_of(sim: td.Simulation, axis: int, key: str) -> slanted.Rows:
    """The row of the inverse permittivity tensor for one component of E, in the cells that a slanted
    surface between lossless dielectrics cuts (:mod:`openem.slanted`)."""
    with _LOCK:
        media, index = _kept(_MEDIA, key, lambda: _media(sim))
    eps = [float(np.real(med.eps_comp(axis, axis, None))) if _is_simple(med) else np.nan for med in media]
    return slanted.inverse_rows(*_stack(sim, axis, index), eps)


def epsilon(sim: td.Simulation, coord_key: str, freq: float | None, key: str) -> np.ndarray:
    """Complex permittivity at the positions of one field component, ``(nx, ny, nz)``. The
    arguments are those of :func:`mix_of`; ``freq`` is also the frequency of the permittivity, and
    another one costs one evaluation only."""
    axis = "xyz".index(coord_key[1])
    mix, media = mix_of(sim, coord_key, freq, key)
    return mix.epsilon([complex(med.eps_comp(axis, axis, freq)) if med.is_spatially_uniform else 1.0
                        for med in media],
                       varying=list(varying(sim, coord_key, freq, key, mix, media)))


def varying(sim: td.Simulation, coord_key: str, freq: float | None, key: str, mix: mixing.Mix,
            media: list):
    """The media that vary in space, for the ``varying`` of :meth:`openem.mixing.Mix.epsilon`:
    their permittivity at the positions of the field component."""
    axis = "xyz".index(coord_key[1])
    at = sim.grid[coord_key]
    with _LOCK:
        index = _kept(_MEDIA, key, lambda: _media(sim))[1]
    for m, med in enumerate(media):
        block = None if med.is_spatially_uniform else mix.where(m)
        if block is None:
            continue
        x, y, z = (np.asarray(getattr(at, a), dtype=np.float64)[b] for a, b in zip("xyz", block))
        boxes = [st.geometry.bounds for st, i in zip(sim.volumetric_structures, index) if i == m]
        if m and boxes:
            lo, hi = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
            x, y, z = (np.clip(v, lo[d], hi[d]) for d, v in enumerate((x, y, z)))
        field = med.eps_comp_on_grid(axis, axis, freq, type(at)(x=x, y=y, z=z))
        yield m, block, np.asarray(field, dtype=np.complex128).reshape([b.stop - b.start for b in block])
