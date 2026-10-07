// SPDX-License-Identifier: GPL-3.0-or-later
// A small 2-D TMz FDTD solver (Ez, Hx, Hy) for the explainer page. Normalized units: dx = 1,
// c = 1, eps0 = mu0 = 1, so dt equals the Courant number S. Ez lives on integer nodes (i, j),
// Hx on (i, j + 1/2), Hy on (i + 1/2, j): the 2-D slice of the Yee cell.
//
// The absorbing layer is a graded lossy layer with matched electric and magnetic conductivity
// (sigma*/mu0 = sigma/eps0). It is reflectionless only at normal incidence, unlike a true PML,
// which is good enough to show what an absorbing boundary is for.
export class FDTD2D {
  constructor(nx, ny, opts = {}) {
    this.nx = nx; this.ny = ny;
    this.npml = opts.npml ?? 18;
    this.S = opts.courant ?? 0.5;
    this.boundary = opts.boundary ?? "absorb";
    const n = nx * ny;
    this.ez = new Float32Array(n); this.hx = new Float32Array(n); this.hy = new Float32Array(n);
    this.eps = new Float32Array(n).fill(1);
    this.pec = new Uint8Array(n);
    this.ca = new Float32Array(n); this.cb = new Float32Array(n);
    this.da = new Float32Array(n); this.db = new Float32Array(n);
    this.source = { kind: "point", x: Math.floor(nx / 2), y: Math.floor(ny / 2), wave: "cw", ppw: 20, amp: 1 };
    this.step_ = 0;
    this.rebuild();
  }

  idx(i, j) { return j * this.nx + i; }

  /** Depth into the absorbing layer, 0 outside it and 1 at the outer edge. */
  depth(i, j) {
    if (this.boundary !== "absorb") return 0;
    const p = this.npml;
    const dx = Math.max(p - i, i - (this.nx - 1 - p), 0);
    const dy = Math.max(p - j, j - (this.ny - 1 - p), 0);
    return Math.min(1, Math.max(dx, dy) / p);
  }

  rebuild() {
    const { nx, ny, S } = this;
    // Polynomial grading of order 3, sized for about 1e-6 normal-incidence reflection.
    const sigmaMax = (4 * Math.log(1e6)) / (2 * this.npml);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = this.idx(i, j);
        const d = this.depth(i, j);
        const sigma = sigmaMax * d * d * d;
        const er = this.eps[k];
        const le = (sigma * S) / (2 * er);
        this.ca[k] = (1 - le) / (1 + le);
        this.cb[k] = S / er / (1 + le);
        const lh = (sigma * S) / 2;
        this.da[k] = (1 - lh) / (1 + lh);
        this.db[k] = S / (1 + lh);
      }
    }
  }

  setCourant(S) { this.S = S; this.rebuild(); }
  setBoundary(b) { this.boundary = b; this.rebuild(); }

  clearFields() {
    this.ez.fill(0); this.hx.fill(0); this.hy.fill(0); this.step_ = 0;
  }

  clearMaterials() { this.eps.fill(1); this.pec.fill(0); this.rebuild(); }

  /** Paint a disc of permittivity (or PEC when eps is "pec") at grid point (ci, cj). */
  paint(ci, cj, radius, eps) {
    const r2 = radius * radius;
    for (let j = Math.max(0, cj - radius); j <= Math.min(this.ny - 1, cj + radius); j++) {
      for (let i = Math.max(0, ci - radius); i <= Math.min(this.nx - 1, ci + radius); i++) {
        if ((i - ci) ** 2 + (j - cj) ** 2 > r2) continue;
        const k = this.idx(i, j);
        if (eps === "pec") { this.pec[k] = 1; this.eps[k] = 1; } else { this.pec[k] = 0; this.eps[k] = eps; }
      }
    }
  }

  fillRect(i0, j0, i1, j1, eps) {
    for (let j = Math.max(0, j0); j <= Math.min(this.ny - 1, j1); j++) {
      for (let i = Math.max(0, i0); i <= Math.min(this.nx - 1, i1); i++) {
        const k = this.idx(i, j);
        if (eps === "pec") { this.pec[k] = 1; this.eps[k] = 1; } else { this.pec[k] = 0; this.eps[k] = eps; }
      }
    }
  }

  waveform(t) {
    const s = this.source;
    const w = (2 * Math.PI) / s.ppw;            // angular frequency, with c = dx = 1
    if (s.wave === "pulse") {
      const tau = 1.2 * s.ppw, t0 = 4 * tau;
      return Math.exp(-(((t - t0) / tau) ** 2)) * Math.sin(w * t);
    }
    const ramp = 1 - Math.exp(-((t / (2 * s.ppw)) ** 2));   // smooth turn-on, no DC kick
    return ramp * Math.sin(w * t);
  }

  step(count = 1) {
    const { nx, ny, ez, hx, hy, ca, cb, da, db, pec } = this;
    for (let c = 0; c < count; c++) {
      // H update, half a step behind E.
      for (let j = 0; j < ny - 1; j++) {
        let k = j * nx;
        for (let i = 0; i < nx - 1; i++, k++) {
          hx[k] = da[k] * hx[k] - db[k] * (ez[k + nx] - ez[k]);
          hy[k] = da[k] * hy[k] + db[k] * (ez[k + 1] - ez[k]);
        }
      }
      // E update, then the soft source, then the PEC mask.
      for (let j = 1; j < ny - 1; j++) {
        let k = j * nx + 1;
        for (let i = 1; i < nx - 1; i++, k++) {
          ez[k] = ca[k] * ez[k] + cb[k] * ((hy[k] - hy[k - 1]) - (hx[k] - hx[k - nx]));
        }
      }
      this.step_ += 1;
      const s = this.source, v = s.amp * this.waveform(this.step_ * this.S);
      if (s.kind === "plane") {
        for (let j = this.npml; j < ny - this.npml; j++) ez[this.idx(s.x, j)] += v * this.S;
      } else {
        ez[this.idx(s.x, s.y)] += v;
      }
      for (let k = 0; k < pec.length; k++) if (pec[k]) ez[k] = 0;
    }
  }

  /** Largest |Ez|, used for display gain. Infinity once any value has gone non-finite, which is
   * what a Courant number above 1/sqrt(2) does after a few hundred steps. */
  peak() {
    let m = 0;
    for (let k = 0; k < this.ez.length; k++) {
      const a = Math.abs(this.ez[k]);
      if (!Number.isFinite(a)) return Infinity;
      if (a > m) m = a;
    }
    return m;
  }
}

/** Diverging blue - white - red map for a value in [-1, 1]. */
export function diverging(v) {
  const x = Math.max(-1, Math.min(1, v));
  if (x >= 0) return [255, Math.round(255 * (1 - 0.82 * x)), Math.round(255 * (1 - 0.86 * x))];
  const y = -x;
  return [Math.round(255 * (1 - 0.84 * y)), Math.round(255 * (1 - 0.6 * y)), 255];
}
