# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Adjoint gradients with respect to geometry parameters (center, size, radius, vertices and so on
of Box, Cylinder, PolySlab and GeometryGroup) computed by perturbing the eps map, rather than by the
continuous surface integral in the tidy3d client; and with respect to the permittivity and the
conductivity of a medium by the same map.

## Why

The tidy3d client with ``local_gradient=True`` computes a geometry-parameter gradient from the
**continuous** shape-derivative formula: sample E and D on the surface of the body and integrate
delta_eps * E_par E_par - delta(1/eps) * D_perp D_perp over it. That assumes the field is well
resolved near the interface. When a feature is only 2 to 4 cells across it departs badly from the
**true slope of the discrete objective**, and not even consistently in one direction. Measured
against our own central differences:

| scene | resolution | parameter | continuous integral / central difference |
|---|---|---|---|
| circular hole in a 3D silicon slab | r = 2.25 cells | radius | 0.09 to 0.23 |
| the same | r = 4.5 cells | radius | 0.87 to 0.97 |
| first step of a photonic crystal case | r about 3.2 cells | radius | 1.63 |
| a 2D box face at a cell center / between cells / on a cell edge | - | gap | 2.49 / 1.04 / 0.71 |

The last row shows something else: after subpixel averaging, eps is **not linear in the face
position within a cell** (the eps against fill fraction that extras produces looks like an S
curve), so the response of the discrete objective to "move the face by 0.3 cells" depends on where
in the cell the face sits: the objective has a ripple with the period of one cell. The two gradients
answer two questions. The eps map gives the slope at the point, ripple included; the continuous
integral comes near the slope over whole cells. A block of 0.52 by 0.81 um on a waveguide at 1.5 um,
OpenEM's own averaging, each size moved through two cells in 17 steps:

| cells per um | size | slope over two cells | eps map: mean, rms about it | integral: the same |
|---|---|---|---|---|
| 20 | length | 13.02 | 13.05, 10.2 | 13.24, 1.3 |
| 20 | width | -17.48 | -17.51, 18.7 | -15.45, 2.4 |
| 40 | length | 15.07 | 15.09, 8.1 | 15.25, 0.4 |
| 40 | width | -18.58 | -18.63, 17.6 | -16.61, 1.5 |

So for a body inside the domain the integral is 1 to 12 % off the trend, and the eps map is exact at
the point while most of what it gives there is ripple. In the two searches that were run both ways the
eps map did not get further (a photonic crystal guide after seven steps: 0.884 against 0.908). For a
body that reaches an absorbing layer only the eps map is right (:data:`AT_LAYERS`).

## How

The discrete chain rule: dJ/dp = sum over nodes of Re[E_fwd . E_adj] * w_node * d(eps_node)/dp.
The first factor is exactly the volume VJP that tidy3d uses for CustomMedium pixels, already
verified against the reference. d(eps)/dp comes from central-differencing the subpixel eps map
(``sim.epsilon`` through tidy3d-extras, the same source as the eps fed to the solver) with respect
to the parameter, so no extra FDTD run is needed. Members of one GeometryGroup whose local boxes do
not overlap are perturbed together and their eps taken in one query: the 780 parameters of one
photonic crystal case need only 3 groups x 2 sides x 3 components = 18 eps queries. With OpenEM's own
averaging a query covers only the cells around what the parameter moves (:func:`_window`); that part
of the map is bit for bit that of the whole simulation.

A medium is differentiated in the same way: the permittivity or conductivity of a ``Medium`` or a
``CustomMedium`` counts in every cell with the share that the averaging gives it there. The client
takes the volume of the body instead, which leaves out what the cells on its surface do.

A body that ends within two cells of an absorbing layer is extruded through it
(:func:`openem.scene.geometry.clip_lines`): its shape there is that two cells before the layer, whatever is
drawn beyond. The fields are then kept through the whole layer, where a node counts with the stretched
volume of its cell.

## Usage

``apply`` installs the patches (autograd_hook.install calls it at the end) and ``revert`` removes
them. The mode comes from ``OPENEM_SHAPEGRAD``:

- ``mirror`` (default): does exactly one thing, namely record a zero gradient for any sub-geometry
  lying entirely on the mirror side of a symmetry plane. What is run takes the other side alone and
  its mirror image (:mod:`openem.scene.mirror`), so those parameters never enter the physics at all. The tidy3d client, however, computes mirrored values
  for them from the unfolded field, which made one gradient norm larger than the reference by
  sqrt(2); the reference solver computes those components as zero. Every other geometry gradient
  still takes tidy3d's continuous surface integral.
- ``eps``: on top of ``mirror``, the gradients with respect to geometry parameters and to the
  permittivity and conductivity of media switch to the eps map, i.e. the discrete chain rule. The
  cost is a number of extra subpixel eps queries per body: about 18 per step in one case and about
  170 in another. A body beside a plane of symmetry counts together with its image, since both move:
  that is the slope of what is returned, and twice what ``mirror`` and the reference give for it
  (four times with two planes). For what a monitor beside the plane sees, ``mirror`` gives the slope
  itself: there the source of the run backwards has an image too (:mod:`openem.scene.images`), and
  here the two have half their strength, since the image of the body is counted already.
- ``0``: install nothing.

Derivatives by the tables of a ``CustomFieldSource`` or ``CustomCurrentSource`` stay the client's in
every mode, and so do those of what comes before such a source. Their scale goes with the pulse:
0.10 ``freq0 / fwidth`` times the finite difference (measured: 2.09, 1.04 and 0.50 at 20, 10 and 5).

``OPENEM_SHAPEGRAD_H`` overrides the eps perturbation step, in um; the default is a twentieth of the
smallest cell with OpenEM's own averaging, and a quarter of it with that of tidy3d-extras.
"""
from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np

from openem import knobs
from openem.scene.kinds import pinned_grid

_STATE: dict = {"on": False, "orig_cmp": None, "orig_proc": None, "sim": None, "index": None}

#: How many extra cells the local box keeps beyond the geometry bounding box; it has to cover every
#: Yee node whose control volume touches the perturbed interface
MARGIN_CELLS = 1.5
COORD_TOL = 1e-9

#: Said of a body that is differentiated by the client's integral although it reaches a layer. The
#: numbers are those of a guide of 0.47 by 0.33 um with a permittivity of 6 at 1.5 um, which runs
#: through both layers, on 10, 20 and 40 cells per um.
AT_LAYERS = (
    "a structure that is differentiated reaches an absorbing layer, where the integral of the tidy3d client "
    "over its surface leaves out what the layer does: for the width of a waveguide that runs through the "
    "layers it came out 14 to 20 % too large, for its permittivity up to 18 % off. Set "
    "OPENEM_SHAPEGRAD=eps for the gradient of such a structure")
_DEBUG = knobs.env("SHAPEGRAD_DEBUG") == "1"


#: The perturbation step as a fraction of the smallest cell, when eps comes from tidy3d-extras. Its
#: subpixel eps against fill fraction is a steep S curve with plateaus, so too small a step (1e-3 um)
#: only touches the few nodes that happen to flip. A quarter of a cell is the same scale as an
#: optimizer step and as the central differences used elsewhere, 0.004 to 0.006 um.
H_FRACTION = 0.25
#: The same for OpenEM's own averaging, which is a smooth function of the shapes but for the cells
#: that it samples: below a hundredth of a cell the sampling shows, and at a quarter of one the
#: derivative with respect to a face that lies on a grid line is off by up to a factor of two.
H_FRACTION_OWN = 0.05


def _h_default(dl_min: float, own: bool = False) -> float:
    env = knobs.env("SHAPEGRAD_H")
    return float(env) if env else (H_FRACTION_OWN if own else H_FRACTION) * dl_min


# ---- Reading and writing geometry parameters, following tidy3d autograd's path convention ----
def _get(geom, sub):
    key, *rest = sub
    val = getattr(geom, key)
    if key == "geometries":
        return _get(val[rest[0]], tuple(rest[1:]))
    if rest:
        return val[rest[0]]
    return val


def _with(geom, sub, value):
    """Return a copy of the geometry with the parameter at path ``sub`` replaced by ``value``."""
    key, *rest = sub
    if key == "geometries":
        k = rest[0]
        geos = list(geom.geometries)
        geos[k] = _with(geos[k], tuple(rest[1:]), value)
        return geom.updated_copy(geometries=geos)
    cur = getattr(geom, key)
    if rest:                               # center[i] / size[i] / slab_bounds[i]
        lst = list(cur)
        lst[rest[0]] = value
        return geom.updated_copy(**{key: tuple(lst)})
    return geom.updated_copy(**{key: value})


def _sub_geometry(geom, sub):
    """The (sub-)geometry being perturbed, used to compute the local box."""
    key, *rest = sub
    if key == "geometries":
        return _sub_geometry(geom.geometries[rest[0]], tuple(rest[1:]))
    return geom


def _scalar_tasks(geom, sub, h):
    """Expand one path into scalar perturbation tasks, [(elem, geom_plus, geom_minus)].

    ``elem`` is the index within an array parameter such as vertices, and None for a scalar
    parameter.
    """
    val = _get(geom, sub)
    arr = np.asarray(val, dtype=float)
    if arr.ndim == 0:
        v = float(arr)
        return [(None, _with(geom, sub, v + h), _with(geom, sub, v - h))]
    tasks = []
    for idx in np.ndindex(arr.shape):
        up, dn = arr.copy(), arr.copy()
        up[idx] += h
        dn[idx] -= h
        tasks.append((idx, _with(geom, sub, up), _with(geom, sub, dn)))
    return tasks


def _reach(geom, sub, elem):
    """The bounds of the part of the (sub-)geometry that the parameter moves: all of it, or for a
    vertex of a PolySlab the edges up to two vertices away. (The slanted sides of one edge end where
    they meet those of its neighbours, so a vertex moves the corners next to it as well.)"""
    body = _sub_geometry(geom, sub)
    if sub[-1] != "vertices" or elem is None:
        return body.bounds
    corners = np.asarray(body.vertices, float)
    lo, hi = (np.asarray(b, float) for b in body.bounds)
    plane = [d for d in range(3) if d != body.axis]
    out = max(np.max(corners.min(axis=0) - lo[plane]), np.max(hi[plane] - corners.max(axis=0)), 0.0)
    near = corners[np.arange(elem[0] - 2, elem[0] + 3) % len(corners)]
    lo[plane] = np.maximum(lo[plane], near.min(axis=0) - out)
    hi[plane] = np.minimum(hi[plane], near.max(axis=0) + out)
    return lo, hi


def _window(sim, lo, hi):
    """The simulation cut down to the box ``lo`` to ``hi`` with two cells more on every side, on the
    same grid lines: all that the averaged eps inside the box depends on. Only for OpenEM's own
    averaging, which makes the map of a whole simulation. ``sim`` has its structures on both sides
    of its planes of symmetry; the part has none.

    Near an absorbing layer that the structures are extruded into, eps does not follow the shapes as
    they are drawn: from two cells inside the layer on it is what it is there
    (:func:`openem.scene.geometry.clip_lines`). Such an end keeps the layer."""
    import tidy3d as td

    from openem.scene import geometry as _geometry
    from openem.scene import media as _media

    if not _media.own_averaging(sim, "Ex"):
        return sim
    centre, size, lines, ends = list(sim.center), list(sim.size), {}, {}
    clips = _geometry.clip_lines(sim)
    for d, a in enumerate("xyz"):
        at = np.asarray(getattr(sim.grid.boundaries, a), float)
        ends[a] = td.Boundary.periodic()
        if sim.size[d] > 0 and at.size > 2:
            i = max(int(np.searchsorted(at, lo[d], side="right")) - 3, 0)
            j = min(int(np.searchsorted(at, hi[d])) + 3, at.size)
            below, above = clips[d]
            layers = sim.num_pml_layers[d]
            near = below is not None and i < below, above is not None and j > above + 1
            # the lines of the layer itself are made again from the last cell before it
            if near[0]:
                i, j = int(layers[0]), max(j, below + 3)
            if near[1]:
                i, j = min(i, above - 2), at.size - int(layers[1])
            if any(near):
                edge = sim.boundary_spec[a]
                ends[a] = td.Boundary(minus=edge.minus if near[0] else td.PECBoundary(),
                                      plus=edge.plus if near[1] else td.PECBoundary())
            at = at[i:j]
            centre[d], size[d] = 0.5 * (at[0] + at[-1]), at[-1] - at[0]
        lines[a] = at
    return sim.updated_copy(
        center=tuple(centre), size=tuple(size), sources=(), monitors=(), symmetry=(0, 0, 0),
        boundary_spec=td.BoundarySpec(**ends),
        grid_spec=td.GridSpec.from_grid(td.Grid(boundaries=td.Coords(**lines))))


def _bounds_union(a, b):
    lo = np.minimum(np.asarray(a[0], float), np.asarray(b[0], float))
    hi = np.maximum(np.asarray(a[1], float), np.asarray(b[1], float))
    return lo, hi


def _overlap(b1, b2) -> bool:
    return bool(np.all(b1[0] <= b2[1]) and np.all(b2[0] <= b1[1]))


def _on_mirror_side(bounds_hi, center, sym_axes) -> bool:
    """Whether the geometry lies entirely on the mirror side of a symmetry plane, i.e. its bounding
    box upper edge is below the symmetry center on any symmetry axis.
    """
    return any(float(bounds_hi[d]) < center[d] - COORD_TOL for d in sym_axes)


class _MonCtx(NamedTuple):
    """Sampling context on the monitor side: per-component node coordinates ``coords`` and volume
    weights ``weights``, the adjoint field map ``E_der``, the monitor frequencies ``freqs``, and the
    frequencies ``eps_freqs`` at which eps is taken (with ``flat=True`` the medium is
    frequency-independent and only the first frequency is used).

    The per-task summation (:func:`_task_contribution`) only reads it, so it travels as one group.
    """

    coords: dict
    weights: dict
    E_der: dict
    freqs: np.ndarray
    eps_freqs: np.ndarray
    flat: bool
    planes: list          # the planes at which the structure is reflected, [(axis, position)]
    stretch: dict         # (component, frequency) -> factors per axis, empty off the layers


class _BoxClamp(NamedTuple):
    """How far the local box is grown and where it is clamped: ``margin`` is the outward growth,
    ``mon_lo``/``mon_hi`` the extent of the monitor box, and ``sym_axes``/``center`` the symmetry
    planes, below which a body counts for nothing. ``drawn`` are the two corners beyond which a body is
    extruded into an absorbing layer.
    """

    margin: np.ndarray
    mon_lo: np.ndarray
    mon_hi: np.ndarray
    sym_axes: list
    center: np.ndarray
    drawn: tuple

    def box(self, lo, hi) -> tuple:
        """The local box of what changes between ``lo`` and ``hi``: through the whole layer where that
        is extruded into one."""
        lo, hi = lo - self.margin, hi + self.margin
        lo = np.where(lo < self.drawn[0], self.mon_lo, np.maximum(lo, self.mon_lo))
        hi = np.where(hi > self.drawn[1], self.mon_hi, np.minimum(hi, self.mon_hi))
        return lo, hi


# ---- Core ----
def _drawn(sim) -> tuple:
    """The two corners of the box in which the averaged eps follows the structures as they are drawn;
    beyond it they are extruded into the absorbing layers (:func:`openem.scene.geometry.clip_lines`)."""
    from openem.scene import geometry, media, subpixel

    lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
    with subpixel.local_subpixel(bool(sim.subpixel)):
        own = media.own_averaging(sim, "Ex")
    if own:
        for d, (below, above) in enumerate(geometry.clip_lines(sim)):
            at = np.asarray(getattr(sim.grid.boundaries, "xyz"[d]), float)
            if below is not None:
                lo[d] = at[below]
            if above is not None:
                hi[d] = at[above]
    return lo, hi


def _reaches_layers(sim, geometry) -> bool:
    """Whether a body ends in an absorbing layer or so near to one that it is extruded through it."""
    for d, (ends, drawn, edge, body) in enumerate(zip(
            sim.num_pml_layers, zip(*_drawn(sim)), zip(*sim.bounds), zip(*geometry.bounds))):
        lo, hi = (a if np.isfinite(a) else b for a, b in zip(drawn, edge))
        below, above = ends[0] and body[0] < lo - COORD_TOL, ends[1] and body[1] > hi + COORD_TOL
        if sim.size[d] > 0 and (below or above):
            return True
    return False


def _through_layers(sim, monitors: list) -> list:
    """The monitors of the fields at the structures, through a whole absorbing layer where the
    structure is extruded into it."""
    import tidy3d as td

    drawn = _drawn(sim)
    ends = [np.asarray(getattr(sim.grid.boundaries, a), float)[[0, -1]] for a in "xyz"]
    out = []
    for monitor in monitors:
        lo, hi = (np.array(b, float) for b in monitor.geometry.bounds)
        for d in range(3):
            if sim.size[d] > 0 and lo[d] <= hi[d]:
                lo[d] = min(lo[d], ends[d][0]) if lo[d] < drawn[0][d] else lo[d]
                hi[d] = max(hi[d], ends[d][1]) if hi[d] > drawn[1][d] else hi[d]
        box = td.Box.from_bounds(tuple(lo), tuple(hi))
        same = np.allclose(box.size, monitor.size) and np.allclose(box.center, monitor.center)
        out.append(monitor if same else monitor.updated_copy(center=box.center, size=box.size))
    return out


def _planes(sim) -> list:
    """The planes of symmetry of a simulation: ``[(axis, position)]``."""
    return [(d, float(sim.center[d])) for d in range(3) if int(sim.symmetry[d]) and sim.size[d] > 0]


def _as_run(sim, idx: int):
    """``(simulation, index, planes)``: the simulation with its structures on both sides of its planes
    of symmetry, where the structure is in it, and no plane, if the structure stays as it is drawn:
    it is symmetric, or its image is drawn as well. Otherwise the simulation as it is, and the planes
    at which the structure is reflected (:func:`openem.scene.mirror.complete`)."""
    from openem.scene import mirror

    whole = mirror.complete(sim)
    for i, structure in enumerate(whole.structures):
        if structure is sim.structures[idx]:
            return whole, i, []
    return sim, idx, _planes(sim)


def _monitor_geometry(info):
    """Coordinates and volume weights of the monitor box:
    ``(coords, weights, mon_lo, mon_hi, dl_min, dl_max)``.
    """
    from tidy3d.components.autograd.derivative_utils import compute_spatial_weights

    E_der = info.E_der_map                       # {Ex,Ey,Ez: (x,y,z,f)}
    coords = {c: [np.asarray(E_der[c].coords[a].values, float) for a in "xyz"] for c in ("Ex", "Ey", "Ez")}
    dl_min = min(float(np.min(np.diff(coords[c][d]))) for c in coords for d in range(3) if len(coords[c][d]) > 1)
    weights = {}
    for c in ("Ex", "Ey", "Ez"):
        w = compute_spatial_weights(E_der[c])
        w3 = np.ones(tuple(len(x) for x in coords[c]))
        if np.ndim(w.values) > 0:
            wv = np.asarray(w.values, float)
            shp = [1, 1, 1]
            for d, a in enumerate("xyz"):
                if a in w.dims:
                    shp[d] = len(coords[c][d])
            w3 = w3 * wv.reshape(shp)
        weights[c] = w3
    mon_lo = np.array([min(float(coords[c][d][0]) for c in coords) for d in range(3)])
    mon_hi = np.array([max(float(coords[c][d][-1]) for c in coords) for d in range(3)])
    dl_max = np.array([max(float(np.max(np.diff(coords[c][d]))) if len(coords[c][d]) > 1 else 0.0
                       for c in coords) for d in range(3)])
    return coords, weights, mon_lo, mon_hi, dl_min, dl_max


def _stretch(sim, coords, freqs) -> dict:
    """``(component, frequency) -> [factors along x, y and z]``: by how much the absorbing layers
    stretch the volumes of the nodes at ``coords``; empty when no node lies in a layer. The fields in a
    layer are those of stretched coordinates, in which the volumes of its cells are complex."""
    from openem import gradient
    from openem.scene import build as scene

    lines = [np.asarray(getattr(sim.grid.boundaries, a), float) for a in "xyz"]
    inner = [(at[int(lo)] - COORD_TOL, at[at.size - 1 - int(hi)] + COORD_TOL)
             for at, (lo, hi) in zip(lines, sim.num_pml_layers)]
    if all(lo <= x[0] and x[-1] <= hi
           for at in coords.values() for x, (lo, hi) in zip(at, inner)):
        return {}
    built = scene.from_simulation(sim)
    out = {}
    for f in freqs:
        plain, stretched = (gradient._volumes(built.grid, layers, built.dt, float(f))
                            for layers in ({}, built.pml))
        for c, at in coords.items():
            factors = []
            for d, x in enumerate(at):
                middle = 0.5 * (lines[d][1:] + lines[d][:-1])
                nodes = middle if "xyz"[d] == c[1] else lines[d][:-1]
                near = np.clip(np.searchsorted(nodes, x - 1e-6), 0, nodes.size - 1)
                share = (stretched[c][d] / plain[c][d])[near]
                factors.append(np.where(np.abs(nodes[near] - x) <= 1e-6, share, 1.0))
            out[(c, float(f))] = factors
    return out


def _expand_tasks(geom, info, h, clamp: _BoxClamp):
    """Expand info.paths into scalar perturbation tasks
    ``[(path, elem, gp, gm, box_lo, box_hi, count)]`` and compute their local boxes.

    A sub-geometry lying entirely on the mirror side becomes no task at all and records a zero
    gradient (the returned ``zero_out``): the lower side of a plane of symmetry is the image of the
    upper one (:mod:`openem.scene.mirror`), and what is drawn there never enters the physics. A body
    on the upper side moves its image as well, which adds the same again. (The surface integral of
    the tidy3d client counts such a body once.) A body across the plane counts as it is, on both
    sides.
    """
    sym_axes, center = clamp.sym_axes, clamp.center
    zero_out: dict = {}
    tasks = []      # (path, elem, gp, gm, box_lo, box_hi, how often it counts)
    for path in info.paths:
        sub = tuple(path[1:])
        for elem, gp, gm in _scalar_tasks(geom, sub, h):
            lo, hi = _bounds_union(_reach(gp, sub, elem), _reach(gm, sub, elem))
            # which side of the plane it is on is a matter of the whole body, not of the part that moves
            top = np.maximum(_sub_geometry(gp, sub).bounds[1], _sub_geometry(gm, sub).bounds[1])
            if sym_axes and _on_mirror_side(top, center, sym_axes):
                if elem is None:
                    zero_out[path] = 0.0
                else:
                    zero_out.setdefault(path, np.zeros(np.asarray(_get(geom, sub), float).shape))
                continue
            body = np.minimum(_sub_geometry(gp, sub).bounds[0], _sub_geometry(gm, sub).bounds[0])
            beside = [d for d in sym_axes if body[d] >= center[d] - h - COORD_TOL]
            tasks.append((path, elem, gp, gm, *clamp.box(lo, hi), 2 ** len(beside)))
    return tasks, zero_out


def _is_cut(task, geom, planes) -> bool:
    """Whether the body of a task crosses a plane of symmetry and is no box. The run then takes its
    upper part and the image of that, whose permittivity is sampled, too coarsely for a difference;
    above the plane the body as it is drawn gives the same."""
    body = _sub_geometry(geom, tuple(task[0][1:]))
    return type(body).__name__ != "Box" and any(
        body.bounds[0][d] < at - COORD_TOL for d, at in planes)


def _batch_nonoverlapping(tasks) -> list[list[int]]:
    """Group tasks whose local boxes do not overlap into one batch; a batch costs only
    2 sides x number of components eps queries.
    """
    batches: list[list[int]] = []
    for ti, t in enumerate(tasks):
        for b in batches:
            if not any(_overlap((t[4], t[5]), (tasks[j][4], tasks[j][5])) for j in b):
                b.append(ti)
                break
        else:
            batches.append([ti])
    return batches


def _delta_eps(sims, box, comps, eps_freqs, h) -> dict:
    """``(comp, f) -> (array of delta_eps/2h, coordinates on all three axes)``, the central
    difference of the subpixel eps maps of the plus and minus perturbations.

    ``sims`` is the pair of perturbed Simulations, ``(sim_p, sim_m)``. The maps come from whoever
    averages the eps the solver is fed (``media.epsilon_in_box``): tidy3d-extras, or OpenEM's own
    averaging where that is the one in use. The solver's is without the conductors
    (``media.as_solved``), so the callers pass the pair without them.
    """
    from openem.scene import media as _media

    sim_p, sim_m = sims
    deps = {}
    for c in comps:
        for f in eps_freqs:
            ep, coords = _media.epsilon_in_box(sim_p, box, c, float(f))
            em, _ = _media.epsilon_in_box(sim_m, box, c, float(f))
            d = (np.asarray(ep, complex) - np.asarray(em, complex)) / (2 * h)
            deps[(c, float(f))] = (d, coords)
    return deps


def _node_contributions(box, deps, mon: _MonCtx):
    """What each node inside ``box`` (its two corners) adds to the derivative: per component and
    frequency ``(component, node coordinates per axis, Re[E_fwd . E_adj * d(eps)/dp] * w)``, with the
    nodes of the eps map matched to those of the monitor. With ``mon.planes`` a node above a plane
    stands for its image too.
    """
    coords, weights, E_der = mon.coords, mon.weights, mon.E_der
    tlo, thi = box
    for c in ("Ex", "Ey", "Ez"):
        for fi, f in enumerate(mon.freqs):
            d, dc = deps[(c, float(mon.eps_freqs[0] if mon.flat else f))]
            sel = []
            for a in range(3):
                if len(coords[c][a]) == 1 and len(dc[a]) == 1:
                    # A flat 2D axis: the single coordinate the monitor gives and the one
                    # sim.epsilon gives may differ (Ez at a cell center against one snapped to 0),
                    # so pair them directly
                    sel.append((np.array([0]), np.array([0])))
                    continue
                m = (dc[a] >= tlo[a] - COORD_TOL) & (dc[a] <= thi[a] + COORD_TOL)
                if not np.any(m):
                    break
                j = np.searchsorted(coords[c][a], dc[a][m])
                j = np.clip(j, 0, len(coords[c][a]) - 1)
                jm = np.clip(j - 1, 0, len(coords[c][a]) - 1)
                near = np.where(np.abs(coords[c][a][jm] - dc[a][m]) < np.abs(coords[c][a][j] - dc[a][m]), jm, j)
                good = np.abs(coords[c][a][near] - dc[a][m]) <= 1e-6
                sel.append((np.flatnonzero(m)[good], near[good]))
            if len(sel) < 3:
                continue
            dsub = d[np.ix_(sel[0][0], sel[1][0], sel[2][0])]
            esub = np.asarray(E_der[c].values)[np.ix_(sel[0][1], sel[1][1], sel[2][1])][..., fi]
            wsub = weights[c][np.ix_(sel[0][1], sel[1][1], sel[2][1])]
            if mon.stretch:
                x, y, z = (k[one[1]] for k, one in zip(mon.stretch[(c, float(f))], sel))
                esub = esub * (x[:, None, None] * y[None, :, None] * z[None, None, :])
            at = [dc[a][sel[a][0]] for a in range(3)]
            for a, middle in mon.planes:
                counts = 1.0 + np.sign(np.where(np.abs(at[a] - middle) < 1e-6, 0.0, at[a] - middle))
                wsub = wsub * counts.reshape([-1 if d == a else 1 for d in range(3)])
            yield c, f, at, np.real(dsub * esub) * wsub


def _task_contribution(task, deps, mon: _MonCtx) -> float:
    """dJ/dp for one scalar task: the sum over the nodes of that task's own local box."""
    path, elem, _, _, tlo, thi, count = task
    val = 0.0
    for c, f, _, part in _node_contributions((tlo, thi), deps, mon):
        if _DEBUG:
            print(f"[shapegrad] path={path} elem={elem} {c} f={f:.4e} nodes={part.shape} "
                  f"contrib={float(part.sum()):+.4e}", flush=True)
        val += (1 if mon.planes else count) * float(part.sum())
    if _DEBUG:
        print(f"[shapegrad] task path={path} elem={elem} -> {val:+.6e}", flush=True)
    return val


#: Media whose permittivity and conductivity are differentiated through the averaged eps map. What
#: other media depend on (poles, coefficients, tensors) stays with the client's volume integral.
PLAIN_MEDIA = ("Medium", "CustomMedium")


def _is_plain(structure, path) -> bool:
    return (path[0] == "medium" and len(path) == 2 and path[1] in ("permittivity", "conductivity")
            and type(structure.medium).__name__ in PLAIN_MEDIA)


def _numerical_medium_vjp(structure, info) -> dict:
    """dJ/dp for the permittivity and the conductivity of a medium: the same sum over the nodes, with
    the change of the averaged eps when the whole medium changes. That is the client's volume
    integral except in the cells that the surface of the body cuts, which the client counts by the
    part of the box they lie in and the solver by its averaging.

    The values of a medium that varies in space share the change of a node as they share its eps, by
    the interpolation of the medium.
    """
    import tidy3d as td

    from openem.gradient import _taking
    from openem.scene import media as _media
    from openem.scene import subpixel as _subpixel

    medium = structure.medium
    sim, idx, planes = _as_run(_STATE["sim"], _STATE["index"])
    freqs = np.atleast_1d(np.asarray(getattr(info.frequencies, "values", info.frequencies), float))
    coords, weights, mon_lo, mon_hi, _, dl_max = _monitor_geometry(info)
    bounds = np.asarray(structure.geometry.bounds, float)
    lo, hi = _BoxClamp(MARGIN_CELLS * dl_max, mon_lo, mon_hi, [], np.zeros(3), _drawn(sim)).box(*bounds)
    box = td.Box.from_bounds(rmin=tuple(lo), rmax=tuple(hi))

    def changed(name, by):
        structures = list(sim.structures)
        structures[idx] = structure.updated_copy(
            medium=medium.updated_copy(**{name: getattr(medium, name) + by}))
        return sim.updated_copy(structures=structures, grid_spec=pinned_grid(sim))

    out = {}
    for path in info.paths:
        name = path[1]
        value = getattr(medium, name)
        least, step = (1.0, 1e-3) if name == "permittivity" else (
            0.0, 1e-3 * 2.0 * np.pi * float(freqs.max()) * td.EPSILON_0)
        below = step if float(np.min(np.asarray(value))) - step >= least else 0.0
        flat = name == "permittivity" and _media.is_freq_independent(sim)
        mon = _MonCtx(coords, weights, info.E_der_map, freqs, freqs[:1] if flat else freqs, flat,
                      planes, _stretch(sim, coords, freqs))
        with _subpixel.local_subpixel(bool(sim.subpixel)):
            pair = changed(name, step), changed(name, -below) if below else sim
            deps = _delta_eps([_media.as_solved(one) for one in pair], box,
                              ("Ex", "Ey", "Ez"), mon.eps_freqs, 0.5 * (step + below))
        total = np.zeros(np.shape(value))
        for _, _, at, part in _node_contributions((lo, hi), deps, mon):
            if total.ndim:
                takes = [_taking(np.asarray(value.coords[a].values, float), at[d], medium.interp_method)
                         for d, a in enumerate("xyz")]
                total += np.einsum("ijk,ia,jb,kc->abc", part, *takes, optimize=True)
            else:
                total = total + part.sum()
        out[path] = total if total.ndim else float(total)
    return out


def _numerical_geometry_vjp(structure, info) -> dict:
    import tidy3d as td

    sim = _STATE["sim"]
    idx = _STATE["index"]
    if sim is None or idx is None:
        raise RuntimeError("shapegrad: the original Simulation is unavailable, so the backward patch "
                           "did not take effect")
    geom = structure.geometry
    E_der = info.E_der_map                       # {Ex,Ey,Ez: (x,y,z,f)}
    freqs = np.atleast_1d(np.asarray(getattr(info.frequencies, "values", info.frequencies), float))
    coords, weights, mon_lo, mon_hi, dl_min, dl_max = _monitor_geometry(info)
    from openem.scene import media, mirror

    h = _h_default(dl_min, own=media.own_averaging(sim, "Ex"))
    if _DEBUG:
        print(f"[shapegrad] dl_min={dl_min:.4g} h={h:.4g}", flush=True)
    margin = MARGIN_CELLS * dl_max + h
    # When the medium is frequency-independent, eps is taken at one frequency only. The test is
    # shared with nb.backend through scene/media.is_freq_independent. This used to recognize only
    # Medium, so PEC, CustomMedium and non-dispersive anisotropic media all went through multi-
    # frequency sampling: the same eps values, merely slower.
    from openem.scene import media as _media
    from openem.scene.poles import is_pec_like
    flat = _media.is_freq_independent(sim)
    eps_freqs = freqs[:1] if flat else freqs

    center = np.asarray(sim.center, float)
    sym_axes = [d for d, _ in _planes(sim)]
    sim, idx, planes = _as_run(sim, idx)

    # 1) expand into scalar tasks and compute their local boxes (mirror-side ones record 0 directly);
    # 2) batch together the tasks whose local boxes do not overlap
    mon = _MonCtx(coords, weights, E_der, freqs, eps_freqs, flat, planes, _stretch(sim, coords, freqs))
    clamp = _BoxClamp(margin, mon_lo, mon_hi, sym_axes, center, _drawn(sim))
    tasks, out = _expand_tasks(geom, info, h, clamp)
    batches = _batch_nonoverlapping(tasks)

    def _apply_all(sign, members, sim):
        g = geom
        for ti in members:
            path, elem = tasks[ti][:2]
            sub = tuple(path[1:])
            value = _get(tasks[ti][2] if sign > 0 else tasks[ti][3], sub)
            if elem is not None:               # one number of an array: the others of it stay
                moved = np.array(_get(g, sub), dtype=float)
                moved[elem] = np.asarray(value, float)[elem]
                value = moved
            g = _with(g, sub, value)
        structures = list(sim.structures)
        structures[idx] = structure.updated_copy(geometry=g)
        return sim.updated_copy(structures=structures, grid_spec=pinned_grid(sim))

    # The eps queries must use the same subpixel convention as the solver; the global extras switch
    # may have been turned off by the mode solve or another path (see media.set_local_subpixel)
    from openem.scene import subpixel as _subpixel
    from tidy3d import config as _config
    saved_flag = _config.simulation.use_local_subpixel
    with _subpixel.local_subpixel(bool(sim.subpixel)):
        if _DEBUG:
            print(f"[shapegrad] sim.subpixel={bool(sim.subpixel)} use_local_subpixel {saved_flag} -> "
                  f"{_config.simulation.use_local_subpixel}", flush=True)
            # Whether the eps_data actually fed to tidy3d in the job is subpixel averaged: count the
            # mixed cells
            try:
                for c in ("eps_xx", "eps_yy", "eps_zz"):
                    ev = np.real(np.asarray(info.eps_data[c].values))
                    u = np.unique(np.round(ev, 4))
                    mixed = int(np.sum((ev > u.min() + 1e-3) & (ev < u.max() - 1e-3)))
                    print(f"[shapegrad] eps_data {c}: n={ev.size} mixed={mixed} distinct={len(u)} min={u.min():.3f} max={u.max():.3f}", flush=True)
            except Exception as _e:
                print("[shapegrad] eps_data check failed", repr(_e)[:80], flush=True)
        for b in batches:
            lo = np.min([tasks[ti][4] for ti in b], axis=0)
            hi = np.max([tasks[ti][5] for ti in b], axis=0)
            box = td.Box.from_bounds(rmin=tuple(lo), rmax=tuple(hi))
            if planes and not any(_is_cut(tasks[ti], geom, planes) for ti in b):
                sim_p, sim_m = (_window(mirror.complete(_apply_all(sign, b, sim)), lo, hi)
                                for sign in (+1, -1))
            else:
                part = _window(sim, lo, hi)
                sim_p, sim_m = _apply_all(+1, b, part), _apply_all(-1, b, part)
            if _DEBUG:
                print(f"[shapegrad] batch of {len(b)} tasks, box {np.round(lo, 4)}..{np.round(hi, 4)}, "
                      f"freqs={eps_freqs.tolist()}", flush=True)
            if not is_pec_like(structure.medium):        # a conductor that moves has to stay in
                sim_p, sim_m = _media.as_solved(sim_p), _media.as_solved(sim_m)
            deps = _delta_eps((sim_p, sim_m), box, ("Ex", "Ey", "Ez"), eps_freqs, h)
            for ti in b:
                path, elem = tasks[ti][0], tasks[ti][1]
                val = _task_contribution(tasks[ti], deps, mon)
                if elem is None:
                    out[path] = val
                else:
                    arr = out.setdefault(path, np.zeros(np.asarray(_get(geom, tuple(path[1:])), float).shape))
                    arr[elem] += val
    return out


# ---- Patches ----
def _mode() -> str:
    return knobs.env("SHAPEGRAD").strip().lower()


def _mirror_side_paths(structure, info) -> list:
    """The geometry paths in info.paths that lie entirely on the mirror side of a symmetry plane.

    Those parameters never enter the physics, so their gradient should be 0.
    """
    sim = _STATE["sim"]
    if sim is None:
        return []
    sym = tuple(int(v) for v in getattr(sim, "symmetry", (0, 0, 0)))
    sym_axes = [d for d in range(3) if sym[d] != 0]
    if not sym_axes:
        return []
    center = np.asarray(sim.center, float)
    out = []
    for path in info.paths:
        if path[0] != "geometry":
            continue
        sg = _sub_geometry(structure.geometry, tuple(path[1:]))
        if _on_mirror_side(np.asarray(sg.bounds[1], float), center, sym_axes):
            out.append(path)
    return out


def _zero_like(structure, path):
    val = np.asarray(_get(structure.geometry, tuple(path[1:])), float)
    return 0.0 if val.ndim == 0 else np.zeros(val.shape)


def apply() -> bool:
    mode = _mode()
    if _STATE["on"] or mode in ("0", "off", "false", ""):
        return False
    if mode not in ("mirror", "eps"):
        raise ValueError(f"OPENEM_SHAPEGRAD={mode!r}: only mirror, eps and 0 are recognized")
    from tidy3d.components.simulation import Simulation
    from tidy3d.components.structure import Structure
    from tidy3d.web.api.autograd import backward as _bw

    orig_cmp = Structure._compute_derivatives
    orig_proc = _bw._process_structure_gradients
    orig_mon = Simulation._make_adjoint_monitors

    def _mon(self, *a, **kw):
        fields, eps = orig_mon(self, *a, **kw)
        return _through_layers(self, fields), _through_layers(self, eps)

    def _proc(sim_data_adj, sim_data_orig, sim_data_fwd, structure_index, *a, **kw):
        prev = (_STATE["sim"], _STATE["index"])
        _STATE["sim"], _STATE["index"] = sim_data_orig.simulation, int(structure_index)
        try:
            return orig_proc(sim_data_adj, sim_data_orig, sim_data_fwd, structure_index, *a, **kw)
        finally:
            _STATE["sim"], _STATE["index"] = prev

    def _cmp(self, derivative_info, vjp_fns=None):
        mirror = set(_mirror_side_paths(self, derivative_info))
        out = {p: _zero_like(self, p) for p in mirror}
        geo = [p for p in derivative_info.paths if p[0] == "geometry" and p not in mirror]
        rest = [p for p in derivative_info.paths if p[0] != "geometry"]
        if mode == "eps":
            plain = [p for p in rest if _is_plain(self, p)]
            rest = [p for p in rest if p not in plain]
            if plain:
                out.update(_numerical_medium_vjp(self, derivative_info.updated_copy(paths=plain, deep=False)))
            if rest:
                out.update(orig_cmp(self, derivative_info.updated_copy(paths=rest, deep=False), vjp_fns=vjp_fns))
            if geo:
                out.update(_numerical_geometry_vjp(self, derivative_info.updated_copy(paths=geo, deep=False)))
        else:
            keep = rest + geo
            if (any(p in geo or _is_plain(self, p) for p in keep) and _STATE["sim"] is not None
                    and _reaches_layers(_STATE["sim"], self.geometry)):
                warnings.warn(AT_LAYERS, stacklevel=2)
            if keep:
                out.update(orig_cmp(self, derivative_info.updated_copy(paths=keep, deep=False), vjp_fns=vjp_fns))
        return out

    _STATE.update(orig_cmp=orig_cmp, orig_proc=orig_proc, orig_mon=orig_mon, on=True, mode=mode)
    if mode == "eps":
        Simulation._make_adjoint_monitors = _mon
    _bw._process_structure_gradients = _proc
    Structure._compute_derivatives = _cmp
    return True


def revert() -> None:
    if not _STATE["on"]:
        return
    from tidy3d.components.simulation import Simulation
    from tidy3d.components.structure import Structure
    from tidy3d.web.api.autograd import backward as _bw
    Simulation._make_adjoint_monitors = _STATE["orig_mon"]
    Structure._compute_derivatives = _STATE["orig_cmp"]
    _bw._process_structure_gradients = _STATE["orig_proc"]
    _STATE["on"] = False
