# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The incident wave of a total-field box from one column of cells along the injection axis.

A plane wave that enters layers stacked along the axis ``a`` keeps its wave vector along the two
other axes ``u`` and ``v``, whatever the layers are. Its field is therefore

    F(u, v, a, t) = C(a, t) exp(i (k_u u + k_v v)),

and with the phase counted from the place of every component, the difference of two neighbours
along ``u`` is ``i kappa_u F`` with ``kappa_u = 2 sin(k_u du / 2) / du``. What is left of the update
of the cells is an update of one column. It is stepped here, with the same time step, the same cells
along ``a`` and the same media as the box, so its fields satisfy the equations of the grid to the
last digit: the box lets nothing out but rounding. This holds at every frequency of the pulse, for
layers with loss and with poles, for conducting ones, and for a box without sides (infinite along
``u`` and ``v``) in cells of one size there.

Cells of different sizes along ``u`` have such a wave too, only that it is no longer the exponential: what
is asked of it is that every difference is ``i kappa_u`` times the value between, with one
``kappa_u``, and from one edge on that gives all others (:func:`across`).

The wave comes from a current sheet two cells before the box. A sheet sends waves both ways; the
one that goes away from the box, and all that comes back from the layers, ends in absorbing cells
that only this column has. The outermost media of the box go on into them: a layer beyond the box is
not part of the incident wave.

The current is such that the wave carries 1 W/m^2 along the axis for a pulse of unit spectrum, at
every frequency (the power of the grid: E on an edge times the mean of the two H beside it), and has
the phase of the pulse at the face that it enters by, on the axis through the centre of the source.
Frequencies at which such a wave would not travel are left out of the pulse.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from openem import cpml
from openem.grid import cyclic_axes, transverse_axes, yee_on_edge
from openem.model import ColumnWave, TFSFSource
from openem.tfsf_oblique import coord, face_terms

#: The sheet lies this many cells before the face that the wave enters by.
BEFORE = 2
#: Plain cells, and absorbing cells, that the column has beyond the box at both ends.
PLAIN, ABSORBING = 12, 60
#: The grading of the absorbing cells, sigma in units of the speed of the wave over the impedance and the
#: cell, alpha in S/m (:func:`alpha_of`).
_GRADING = cpml.PMLParams(num_layers=ABSORBING, sigma_max=2.0, kappa_max=3.0)
#: Below this ratio of the wave numbers along the axis and along the face a wave is left out.
_GRAZING = 0.02


def alpha_of(freq0: float) -> float:
    """The alpha of the absorbing cells (S/m) for a pulse around ``freq0``.

    A small alpha keeps waves that hardly travel along the axis from growing there (with none they do,
    slowly). It has to stay well below ``omega EPSILON_0``, or the cells let the wave through to their end
    and back: 0.05 does so from 30 GHz on, and below that it goes down with the frequency.
    """
    return min(0.05, 0.03 * 2.0 * np.pi * freq0 * cpml.EPSILON_0)


def kappa_of(k: float, cells: np.ndarray) -> float:
    """The :func:`kappa` of a wave that turns by ``k`` (rad/m) times their length over ``cells`` (m)
    of different sizes: a cell ``d`` turns it by ``2 arcsin(kappa d / 2)``."""
    out = k
    for _ in range(50):
        half = out * cells / 2.0
        if np.abs(half).max() >= 1.0:
            raise ValueError(f"the cells across a TFSF box, up to {cells.max():.3g} m, are too "
                             "large for its wave: take more cells per wavelength")
        step = ((2.0 * np.arcsin(half) - k * cells).sum()
                / (cells / np.sqrt(1.0 - half ** 2)).sum())
        out -= step
        if abs(step) <= 1e-15 * abs(k):
            break
    return float(out)


def across(edges: np.ndarray, kap: float, k: float, origin: float, lo: int, hi: int
           ) -> tuple[np.ndarray, np.ndarray]:
    """The wave along ``u`` on a grid of cells of different sizes, on all edges and at all centres; zero
    further than a cell from the edges ``lo`` to ``hi``.

    With ``E`` on the edges and ``H`` at the centres, ``H[i] - H[i-1] = i kappa (the distance of the
    two centres) E[i]`` and ``E[i+1] - E[i] = i kappa (the cell) H[i]``. It starts at the edge nearest to
    ``origin`` as ``exp(i k (u - origin))`` and runs from there to both sides.
    """
    cells = np.diff(edges)
    e, h = np.zeros(edges.size, np.complex128), np.zeros(cells.size, np.complex128)
    between = np.empty(cells.size)
    between[1:] = 0.5 * (cells[1:] + cells[:-1])
    between[0] = cells[0]
    s = int(np.clip(np.argmin(np.abs(edges - origin)), lo, hi))
    e[s] = np.exp(1j * k * (edges[s] - origin))
    half = kap * between[s] / 2.0
    h[s], h[s - 1] = (e[s] * (np.sqrt(1.0 - half ** 2) + sign * half) for sign in (1j, -1j))
    for i in range(s + 1, hi + 2):
        e[i] = e[i - 1] + 1j * kap * cells[i - 1] * h[i - 1]
        if i <= hi:
            h[i] = h[i - 1] + 1j * kap * between[i] * e[i]
    for i in range(s - 1, lo - 2, -1):
        e[i] = e[i + 1] - 1j * kap * cells[i] * h[i]
        if i >= lo:
            h[i - 1] = h[i] - 1j * kap * between[i] * e[i]
    return e, h


def _index_sq(w: ColumnWave, axis: int, omega: np.ndarray, dt: float) -> np.ndarray:
    """The relative permittivity that the grid has for the field along ``axis`` (0, 1, 2 for u, v,
    a) at the sheet, poles and conductivity included."""
    n1 = w.dl.size
    turn = np.exp(-1j * omega * dt)
    out = np.full(omega.shape, w.eps[axis, w.sheet], dtype=np.complex128)
    if w.sigma is not None:
        rate = 2.0 * np.tan(omega * dt / 2.0) / dt
        out += 1j * w.sigma[axis, w.sheet] / (cpml.EPSILON_0 * rate)
    if w.poles is not None:
        owner, am1, b = w.poles
        for k in np.flatnonzero(owner == axis * n1 + w.sheet):
            for pa, pb in ((am1[k], b[k]), (np.conj(am1[k]), np.conj(b[k]))):
                out += pb * (1.0 + turn) / (turn - 1.0 - pa)
    return out


def kappa(k: float, step: float) -> float:
    """What a difference over ``step`` makes of ``exp(i k x)``, over ``i exp(i k x)``."""
    return 2.0 * np.sin(k * step / 2.0) / step


def drive(w: ColumnWave, pulse: np.ndarray, dt: float, e_t: tuple[float, float],
          cos_theta: float, before: float, index: float | None = None,
          averaged=(0.0, 0.0)) -> np.ndarray:
    """The two currents (along u and v, A/m) of the sheet at the half steps.

    ``pulse`` is the source at the half steps, ``e_t`` the part of the unit vector of the electric
    field along u and v, ``cos_theta`` the cosine of the angle of the wave, and ``before`` how far
    before the face of the box the sheet lies (m). At the face the wave has the phase of the pulse;
    with an ``index`` the way there is taken off as for a wave that goes straight at it in a medium
    of that index.

    The wave carries unit power as the monitors have it: those of a part of the domain take the
    fields at the corners of the cells, means of two neighbours, which a wave that turns by
    ``averaged`` from one cell to the next along u and v makes smaller. (Zero along an axis without
    sides, where they take the sums of the grid itself.)
    """
    size = 1 << int(np.ceil(np.log2(2 * pulse.size)))
    parts = np.fft.ifft(pulse, size)                      # pulse = sum parts exp(-i omega t)
    omega = 2.0 * np.pi * np.fft.fftfreq(size, dt)
    positive = np.abs(omega)
    positive[0] = positive[1]
    rate = 2.0 * np.sin(positive * dt / 2.0) / dt         # the time derivative of the grid
    ku, kv = w.kappa
    along = float(np.hypot(ku, kv))
    p_hat = (np.array([ku, kv]) / along if along > 0.0
             else np.array(e_t) / np.hypot(*e_t))
    s_hat = np.array([-p_hat[1], p_hat[0]])
    step = float(w.dl[w.sheet])
    index_sq = _index_sq(w, 0, positive, dt)
    kz_sq = index_sq * (rate / cpml.C_0) ** 2 - along ** 2       # of the differences, squared
    goes = kz_sq.real > (_GRAZING * along) ** 2
    kz = np.sqrt(np.where(goes, kz_sq, 1.0))
    angle = 2.0 * np.arcsin(kz * step / 2.0)                      # over one cell
    goes &= np.abs(angle) < 0.9 * np.pi
    mean = np.cos(angle / 2.0)
    eps_rate, mu_rate = rate * cpml.EPSILON_0 * index_sq, rate * cpml.MU_0
    # the amplitudes of the two polarizations that carry unit power, and the sheet that makes them
    a_s, a_p = float(np.dot(e_t, s_hat)), float(np.dot(e_t, p_hat)) / cos_theta
    # the shares of the power in E_u H_v and in E_v H_u, whose fields are averaged along u and v
    shares = ((a_p * p_hat) ** 2 + (a_s * s_hat) ** 2
              + a_p * a_s * p_hat * s_hat * (cos_theta + 1.0 / cos_theta))
    less = float(np.dot(shares, np.cos(0.5 * np.asarray(averaged)) ** 2))
    e_s = np.sqrt(2.0 / (kz / mu_rate * mean * less).real.clip(1e-300))
    e_p = np.sqrt(2.0 / (eps_rate / kz * mean * less).real.clip(1e-300))
    j_s = -e_s * 2.0 * np.sin(angle) / (mu_rate * step)
    j_p = -e_p * 2.0 * np.sin(angle) * eps_rate / (kz ** 2 * step)
    way = angle / step if index is None else positive * index / cpml.C_0
    back = np.where(goes, np.exp(-1j * way * before), 0.0)
    out = np.empty((2, pulse.size), dtype=np.complex128)
    for i in range(2):
        gain = back * (a_s * s_hat[i] * j_s + a_p * p_hat[i] * j_p)
        gain = np.where(omega < 0.0, np.conj(gain), gain)
        out[i] = np.fft.fft(parts * gain)[:pulse.size]
    return out


def columns(t: TFSFSource) -> tuple[np.ndarray, np.ndarray]:
    """The columns of the two tables of :func:`tables` as indices along the injection axis: of E
    from the edge ``box_lo``, of H from the cell before it. Only those at the two faces when the
    box has no sides."""
    a = t.axis
    lo, hi = t.box_lo[a], t.box_hi[a]
    if all(q in t.open_axes for q in cyclic_axes(a)):
        return np.array([lo, hi]), np.array([lo - 1, hi])
    return np.arange(lo, hi + 1), np.arange(lo - 1, hi + 1)


class _Mixed:
    """The cells that a dispersive medium fills in part, stepped as in
    ``kernels/dispersion_mix.cu``. The fields are complex here, so every pole stands beside its
    conjugate and no real part is taken."""

    def __init__(self, mix, n1: int, dt: float):
        self.at = mix.comp * n1 + mix.cell
        self.k1, self.k2, self.rest, self.inv = mix.coefficients()
        n = mix.n_entry
        self.arith = self._both(mix.p_ofs, mix.pa, mix.pb, 1.0, n)
        self.harm = self._both(mix.q_ofs, mix.qa, mix.qb, 0.5, n)
        self.step = dt / cpml.EPSILON_0
        self.total, self.d = np.zeros((2, n), np.complex128)

    @staticmethod
    def _both(ofs, am1, b, weight, n):
        owner = np.concatenate([np.repeat(np.arange(n), np.diff(ofs))] * 2)
        am1, b = (np.asarray(x, np.complex128) for x in (am1, weight * b))
        return (owner, np.concatenate([am1, np.conj(am1)]), np.concatenate([b, np.conj(b)]),
                np.zeros(owner.size, np.complex128), n)

    @staticmethod
    def _half(poles, drive):
        owner, am1, b, p, n = poles
        p += am1 * p + b * drive[owner]
        return np.bincount(owner, p.real, n) + 1j * np.bincount(owner, p.imag, n)

    def before(self, e):
        """Both sets of poles as far as E at the whole step takes them."""
        self.sums = self._half(self.arith, e[self.at]), self._half(self.harm, self.d)

    def after(self, e, curl):
        """The new E from the curl of H at the half step."""
        self.total += self.step * curl[self.at]
        sp, sq = self.sums
        self.d = (self.total - self.k1 * sq - self.rest * sp) * self.inv
        e[self.at] = new = self.k2 * self.d + sq
        for (owner, _, b, p, _), drive in ((self.arith, new), (self.harm, self.d)):
            p += b * drive[owner]


def tables(t: TFSFSource, dt: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Step the column and return the incident field at the columns of :func:`columns`:
    ``e_tab[n]`` is E at ``n dt`` and ``h_tab[n]`` H at ``(n + 1/2) dt``, each ``(columns, 3)`` for
    the components along u, v and the axis, without the phase along u and v."""
    w = t.column
    if n_steps > w.drive.shape[1]:
        raise ValueError(f"asked to run {n_steps} steps, but the pulse of the TFSF source was only "
                         f"sampled at {w.drive.shape[1]}")
    n1 = w.dl.size
    ku, kv = (1j * k for k in w.kappa)
    dual = np.empty(n1)
    dual[1:] = 0.5 * (w.dl[1:] + w.dl[:-1])
    dual[0] = w.dl[0]
    ch = dt / cpml.MU_0
    loss = (np.zeros_like(w.eps) if w.sigma is None else w.sigma * dt / (2.0 * cpml.EPSILON_0))
    coupling = np.zeros(3 * n1)
    if w.poles is not None:
        owner = np.concatenate([w.poles[0]] * 2)
        am1 = np.concatenate([w.poles[1], np.conj(w.poles[1])])
        b = np.concatenate([w.poles[2], np.conj(w.poles[2])])
        p = np.zeros(owner.size, np.complex128)
        cells, at = np.unique(owner, return_inverse=True)
        np.add.at(coupling, owner, b.real)
    den = w.eps + loss + coupling.reshape(3, n1)
    ca, cb = (w.eps - loss) / den, dt / cpml.EPSILON_0 / den

    mixed = None if w.mix is None else _Mixed(w.mix, n1, dt)

    # absorbing cells at both ends, matched to the medium there
    grade, grading = {}, replace(_GRADING, alpha_max=w.alpha)
    for f in ("E", "H"):
        a_, b_, k_ = np.zeros(n1), np.zeros(n1), np.ones(n1)
        for side, end in (("lo", 0), ("hi", n1 - 1)):
            speed = 1.0 / float(np.sqrt(max(w.eps[0, end], 1.0)))
            c = cpml.graded(grading, side, dt, speed / (cpml.ETA_0 * float(w.dl[end])), 1.0)
            here = slice(0, ABSORBING) if side == "lo" else slice(n1 - ABSORBING, n1)
            a_[here], b_[here] = getattr(c, f"a_{f}"), getattr(c, f"b_{f}")
            k_[here] = getattr(c, f"inv_kappa_{f}")
        grade[f] = (a_, b_, k_, np.zeros((2, n1), np.complex128))

    def stretched(d, f):
        a_, b_, k_, psi = grade[f]
        psi *= b_
        psi += a_ * d
        return d * k_ + psi

    e, h = np.zeros((3, n1), np.complex128), np.zeros((3, n1), np.complex128)
    de, dh = np.zeros((2, n1), np.complex128), np.zeros((2, n1), np.complex128)
    curl = np.empty((3, n1), np.complex128)
    sheet, first = w.drive / dual[w.sheet], w.first - t.box_lo[t.axis]
    at_e, at_h = (c + first for c in columns(t))
    e_tab = np.zeros((n_steps + 1, at_e.size, 3), np.complex64)
    h_tab = np.zeros((n_steps, at_h.size, 3), np.complex64)
    for n in range(n_steps):
        de[:, :-1] = (e[:2, 1:] - e[:2, :-1]) / w.dl[:-1]
        s = stretched(de, "H")
        h[0] += ch * (s[1] - kv * e[2])
        h[1] += ch * (ku * e[2] - s[0])
        h[2] += ch * (kv * e[0] - ku * e[1])
        h_tab[n] = h[:, at_h].T
        dh[:, 1:] = (h[:2, 1:] - h[:2, :-1]) / dual[1:]
        s = stretched(dh, "E")
        curl[0] = kv * h[2] - s[1]
        curl[1] = s[0] - ku * h[2]
        curl[2] = ku * h[1] - kv * h[0]
        curl[:2, w.sheet] -= sheet[:, n]
        if w.poles is not None:
            flat = e.reshape(-1)
            dp = am1 * p + b * flat[owner]
            p += dp
            taken = np.bincount(at, dp.real) + 1j * np.bincount(at, dp.imag)
            curl.reshape(-1)[cells] -= cpml.EPSILON_0 / dt * taken
        if mixed is not None:
            mixed.before(e.reshape(-1))
        e *= ca
        e += cb * curl
        if mixed is not None:
            mixed.after(e.reshape(-1), curl.reshape(-1))
        if w.held is not None:
            e[w.held] = 0.0
        if w.poles is not None:
            p += b * e.reshape(-1)[owner]
        e_tab[n + 1] = e[:, at_e].T
    return e_tab, h_tab


def uneven(dl: np.ndarray, lo: int, hi: int) -> bool:
    """Whether the cells from ``lo - 1`` to ``hi`` are of different sizes."""
    dl = dl[lo - 1:hi + 1]
    return bool(np.ptp(dl) > 1e-6 * dl.mean())


def faces(t: TFSFSource, grid, ch: float) -> tuple[list[dict], list[dict]]:
    """What the faces of the box add to E and to H: ``(for E, for H)``, one entry per face and
    pair of components. The component ``comp`` gets, on the points ``start`` + (p, q) along the two
    axes ``over`` of the face, ``shape`` of them,

        coef * table[n, column + follow_p p + follow_q q, inc] * phase_p[p] * phase_q[q]

    (times its ``cb`` for E), with the table of the other field."""
    a, w = t.axis, t.column
    u, v = cyclic_axes(a)
    place = {u: 0, v: 1, a: 2}
    k = {u: w.k_t[0], v: w.k_t[1]}
    origin = {u: w.origin[0], v: w.origin[1]}
    # an axis whose cells in the box are of different sizes: the wave there, on edges and centres
    graded = {q: across(grid.axes[q].edges, kap, k[q], origin[q], t.box_lo[q], t.box_hi[q])
              for q, kap in zip((u, v), w.kappa)
              if k[q] and q not in t.open_axes and uneven(grid.axes[q].dl, t.box_lo[q], t.box_hi[q])}
    stored = dict(zip(("H", "E"), columns(t)))            # what adds to H is E, and the other way
    out = {"E": [], "H": []}
    for term in face_terms(a, (1.0,) * 3, (1.0,) * 3, t.box_lo, t.box_hi, grid, ch, t.open_axes):
        comp, normal, magnetic = term["comp"], term["fixed_ax"], term["kind"] == "H"
        over = transverse_axes(normal)
        on_edge = yee_on_edge(comp, magnetic)
        shape = tuple(t.box_hi[q] - t.box_lo[q] + int(on_edge[q] and q not in t.open_axes)
                      for q in over)
        start = [0, 0, 0]
        start[normal] = term["fixed_idx"]
        for q in over:
            start[q] = t.box_lo[q]
        beside = list(start)
        beside[normal] = term["inc_idx_n"]                # where the incident field is taken
        phases = []
        for q, count in zip(over, shape):
            if q == a:
                phases.append(np.ones(count, np.complex128))
                continue
            at_edge = yee_on_edge(term["inc"], not magnetic)[q]
            if q in graded:
                phases.append(graded[q][0 if at_edge else 1][beside[q]:beside[q] + count])
                continue
            points = (grid.axes[q].edges if at_edge
                      else grid.axes[q].centers)[beside[q]:beside[q] + count]
            phases.append(np.exp(1j * k[q] * (points - origin[q])))
        if normal in graded:
            at_edge = yee_on_edge(term["inc"], not magnetic)[normal]
            phases[0] = phases[0] * graded[normal][0 if at_edge else 1][beside[normal]]
        elif normal != a:
            x = coord(grid, term["inc"], not magnetic, beside)[normal]
            phases[0] = phases[0] * np.exp(1j * k[normal] * (x - origin[normal]))
        out[term["kind"]].append({
            "comp": comp, "inc": place[term["inc"]], "coef": term["coef"],
            "start": tuple(start), "over": over, "shape": shape,
            "column": int(np.searchsorted(stored[term["kind"]], beside[a])),
            "follow": tuple(int(q == a) for q in over), "phases": phases})
    return out["E"], out["H"]
