// SPDX-License-Identifier: GPL-3.0-or-later
// A radiation pattern in three dimensions on a plain 2D canvas: the directivity over all directions
// as a surface around the origin. Its distance from the origin and its colour both follow the level
// in dBi over the 30 dB below the top of the scale, as the rings of the polar plots beside it do.
// The facets are painted from the back to the front, which is right for a surface that every ray
// from the origin meets once.

const SPAN = 30;                          // dB from the rim of the scale to the origin
const FLOOR = 0.03;                       // the distance of the weakest directions: the surface stays closed
const RAMP = [[44, 62, 143], [42, 159, 214], [27, 175, 122], [237, 161, 0], [226, 69, 44]];   // weak to strong
const HALF_PI = Math.PI / 2;

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The colour of a level from 0 (weak) to 1 (strong), as three numbers from 0 to 255. */
function ramp(v) {
  const s = clamp(v, 0, 1) * (RAMP.length - 1), k = Math.min(Math.floor(s), RAMP.length - 2), f = s - k;
  return RAMP[k].map((c, i) => c + (RAMP[k + 1][i] - c) * f);
}

function inside(x, y, quad) {             // is the point in the four-sided figure (corners in turn)?
  let odd = false;
  for (let i = 0, j = 3; i < 4; j = i++) {
    const [xi, yi] = quad[i], [xj, yj] = quad[j];
    if ((yi > y) !== (yj > y) && x < xi + (y - yi) / (yj - yi) * (xj - xi)) odd = !odd;
  }
  return odd;
}

export class Pattern3D {
  /**
   * @param canvas  the canvas to draw on
   * @param opts    css(name): a value of the style sheet;
   *                onHover(null or {theta, phi, dbi}): the direction under the pointer, in degrees
   */
  constructor(canvas, opts) {
    this.cv = canvas; this.opts = opts;
    this.cam = { az: -1.05, el: 0.5, zoom: 1 };
    this.facets = []; this.points = []; this.painted = []; this.top = 0; this.drag = null;
    canvas.addEventListener("pointerdown", (e) => {
      this.drag = { x: e.clientX, y: e.clientY };
      canvas.setPointerCapture(e.pointerId); canvas.classList.add("drag");
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!this.drag) { this.point(e.offsetX, e.offsetY); return; }
      this.cam.az -= (e.clientX - this.drag.x) * 0.008;
      this.cam.el = clamp(this.cam.el + (e.clientY - this.drag.y) * 0.008, -HALF_PI, HALF_PI);
      this.drag = { x: e.clientX, y: e.clientY };
      this.draw();
    });
    const end = () => { this.drag = null; canvas.classList.remove("drag"); };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("pointerleave", () => this.opts.onHover(null));
    canvas.addEventListener("dblclick", () => { this.cam = { az: -1.05, el: 0.5, zoom: 1 }; this.draw(); });
    canvas.addEventListener("wheel", (e) => {            // the wheel and a pinch zoom
      e.preventDefault();
      this.cam.zoom = clamp(this.cam.zoom * Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : e.ctrlKey ? 0.01 : 0.002)), 0.5, 6);
      this.draw();
    }, { passive: false });
    new ResizeObserver(() => this.draw()).observe(canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
  }

  /** The distance from the origin that stands for a level in dBi. */
  reach(dbi) { return Math.max(FLOOR, clamp((dbi - this.top + SPAN) / SPAN, 0, 1)); }

  /**
   * @param theta  angles from the +z axis in degrees, 0 to 180
   * @param phi    angles around it from +x towards +y in degrees, 0 to 360
   * @param dbi    the level of every direction: one row per theta
   * @param top    the level at the rim of the scale
   */
  set(theta, phi, dbi, top) {
    this.top = top; this.theta = theta; this.phi = phi; this.dbi = dbi;
    const rad = Math.PI / 180;
    this.points = theta.map((th, i) => phi.map((ph, j) => {
      const r = this.reach(dbi[i][j]), s = Math.sin(th * rad);
      return [r * s * Math.cos(ph * rad), r * s * Math.sin(ph * rad), r * Math.cos(th * rad)];
    }));
    this.facets = [];
    for (let i = 0; i + 1 < theta.length; i++) for (let j = 0; j + 1 < phi.length; j++) {
      const level = (dbi[i][j] + dbi[i + 1][j] + dbi[i + 1][j + 1] + dbi[i][j + 1]) / 4;
      const a = this.points[i][j], b = this.points[i + 1][j], c = this.points[i + 1][j + 1], d = this.points[i][j + 1];
      const u = [c[0] - a[0], c[1] - a[1], c[2] - a[2]], v = [d[0] - b[0], d[1] - b[1], d[2] - b[2]];
      const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], len = Math.hypot(...n) || 1;
      this.facets.push({ i, j, level, color: ramp((level - top + SPAN) / SPAN), normal: n.map((x) => x / len),
        theta: (theta[i] + theta[i + 1]) / 2, phi: (phi[j] + phi[j + 1]) / 2 });
    }
    this.draw();
  }

  /** The level in the direction of a unit vector, from the nearest direction of the table. */
  towards(e) {
    const th = Math.acos(clamp(e[2], -1, 1)) * 180 / Math.PI, ph = (Math.atan2(e[1], e[0]) * 180 / Math.PI + 360) % 360;
    const near = (list, v) => list.reduce((best, x, k) => (Math.abs(x - v) < Math.abs(list[best] - v) ? k : best), 0);
    return this.dbi[near(this.theta, th)][near(this.phi, ph)];
  }

  draw() {
    const cv = this.cv, w = cv.clientWidth, h = cv.clientHeight, dpr = window.devicePixelRatio || 1;
    if (!w || !h) return;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cv.getContext("2d"), css = this.opts.css;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    if (!this.facets.length) return;
    const { az, el } = this.cam;
    const back = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];       // towards the eye
    const right = [-Math.sin(az), Math.cos(az), 0];
    const up = [back[1] * right[2] - back[2] * right[1], back[2] * right[0] - back[0] * right[2], back[0] * right[1] - back[1] * right[0]];
    const bar = 44, R = 0.44 * Math.min(w - bar, h) * this.cam.zoom, cx = (w - bar) / 2, cy = h / 2;
    const flat = (p) => [cx + R * dot(p, right), cy - R * dot(p, up), dot(p, back)];
    const at = this.points.map((row) => row.map(flat));

    // the six half axes: what is behind the surface first, what points at the eye after it
    const axisColor = css("--ink-2"), halves = [];
    for (let d = 0; d < 3; d++) for (const sign of [1, -1]) {
      const e = [0, 0, 0];
      e[d] = sign;
      halves.push({ e, d, sign, front: dot(e, back) > 0, from: this.reach(this.towards(e)) });
    }
    const half = (a, solid) => {
      const p = flat(a.e.map((x) => x * (solid ? a.from : 0))), q = flat(a.e.map((x) => x * 1.1));
      g.strokeStyle = axisColor; g.lineWidth = 1; g.setLineDash(a.sign > 0 ? [] : [3, 3]);
      g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke();
      g.setLineDash([]);
    };
    for (const a of halves) if (!a.front) half(a, false);

    this.painted = this.facets.map((f) => {
      const quad = [at[f.i][f.j], at[f.i + 1][f.j], at[f.i + 1][f.j + 1], at[f.i][f.j + 1]];
      return { f, quad, depth: (quad[0][2] + quad[1][2] + quad[2][2] + quad[3][2]) / 4 };
    }).sort((p, q) => p.depth - q.depth);
    g.lineWidth = 0.5; g.lineJoin = "round";
    for (const { f, quad } of this.painted) {
      const light = 0.7 + 0.3 * Math.abs(dot(f.normal, back));
      const color = `rgb(${f.color.map((c) => Math.round(c * light)).join(",")})`;
      g.beginPath();
      g.moveTo(quad[0][0], quad[0][1]);
      for (let k = 1; k < 4; k++) g.lineTo(quad[k][0], quad[k][1]);
      g.closePath();
      g.fillStyle = color; g.fill();
      g.strokeStyle = color; g.stroke();          // closes the hairlines between neighbours
    }
    for (const a of halves) if (a.front) half(a, true);

    g.font = "600 12px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    const surface = css("--surface");
    for (const a of halves) {
      if (a.sign < 0) continue;
      const p = flat(a.e.map((x) => x * 1.2)), text = "+" + "xyz"[a.d];
      g.lineWidth = 3; g.strokeStyle = surface; g.strokeText(text, p[0], p[1]);
      g.fillStyle = axisColor; g.fillText(text, p[0], p[1]);
    }

    // the scale: colour against dBi, on a strip of its own that a zoomed surface does not reach
    const x0 = w - bar + 8, y0 = 0.2 * h, len = 0.6 * h;
    g.fillStyle = surface; g.fillRect(w - bar, 0, bar, h);
    for (let k = 0; k < len; k++) {
      g.fillStyle = `rgb(${ramp(1 - k / len).map(Math.round).join(",")})`;
      g.fillRect(x0, y0 + k, 10, 1.5);
    }
    g.font = "11px system-ui, sans-serif"; g.textAlign = "left"; g.fillStyle = axisColor;
    for (const [frac, level] of [[0, this.top], [1 / 3, this.top - 10], [2 / 3, this.top - 20], [1, this.top - SPAN]]) {
      g.fillText(String(level), x0 + 14, y0 + frac * len);
    }
    g.fillText("dBi", x0, y0 - 14);
  }

  /** Tell what direction is under the pointer: the facet painted last there. */
  point(x, y) {
    for (let k = this.painted.length - 1; k >= 0; k--) {
      const { f, quad } = this.painted[k];
      if (inside(x, y, quad)) { this.opts.onHover({ theta: f.theta, phi: f.phi, dbi: f.level }); return; }
    }
    this.opts.onHover(null);
  }
}
