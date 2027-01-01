// SPDX-License-Identifier: GPL-3.0-or-later
// The field on a plane as a picture on a plain 2D canvas: its magnitude as shades of one colour
// with the scale beside it, the two axes of the plane with their coordinates, and the outlines of
// the objects over it. The samples sit on grid lines of the simulation, which are not evenly
// spaced, so every pixel looks its value up by its coordinates.

const AX = "xyz";
const PAD = { left: 56, right: 80, top: 10, bottom: 40 };   // room for the axes and the scale
const TALLEST = 460;                      // of the picture itself, in CSS pixels
const FLOOR_DB = -40;                     // the weak end of the dB scale
const BLUES = [[204, 227, 253], [132, 185, 243], [37, 125, 224], [14, 61, 126]];
const FONT = "11px system-ui, -apple-system, 'Segoe UI', sans-serif";

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const text = (v) => String(Number(v.toPrecision(6)));

function niceStep(raw) {
  const p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}

/** A CSS colour as three numbers from 0 to 255. */
function rgb(color) {
  const c = document.createElement("canvas");
  c.width = c.height = 1;
  const g = c.getContext("2d");
  g.fillStyle = color; g.fillRect(0, 0, 1, 1);
  return [...g.getImageData(0, 0, 1, 1).data.slice(0, 3)];
}

/** For positions along an axis, the sample below each and how far it is on the way to the next. */
function lookup(coords, at) {
  const index = new Int32Array(at.length), part = new Float32Array(at.length);
  let i = 0;
  for (let k = 0; k < at.length; k++) {
    while (i < coords.length - 2 && coords[i + 1] <= at[k]) i++;
    index[k] = i;
    part[k] = coords.length > 1 ? clamp((at[k] - coords[i]) / (coords[i + 1] - coords[i] || 1), 0, 1) : 0;
  }
  return { index, part };
}

export class FieldMap {
  /**
   * @param canvas  the canvas to draw on; its height follows the shape of the plane
   * @param opts    css(name): a value of the style sheet;
   *                cutObject(object, a, b, n, position, tolerance): what an object leaves on a plane;
   *                captions: {linear, db}, the words under the scale;
   *                onHover(null or {u, v, level, db}): the point under the pointer, its magnitude
   *                as a part of the largest one and in dB below it
   */
  constructor(canvas, opts) {
    this.cv = canvas; this.opts = opts;
    this.field = null; this.values = null; this.objects = []; this.unit = "";
    this.scale = "linear"; this.outlines = true; this.box = null;
    canvas.addEventListener("pointermove", (e) => {
      const r = canvas.getBoundingClientRect();
      opts.onHover(this.point(e.clientX - r.left, e.clientY - r.top));
    });
    canvas.addEventListener("pointerleave", () => opts.onHover(null));
    new ResizeObserver(() => this.draw()).observe(canvas.parentElement || canvas);
  }

  /** Show the map of one frequency of a field: {coords, abs, axes, normal, position}. */
  set(field, k, objects = [], unit = "") {
    this.field = field; this.values = field.abs[k]; this.objects = objects; this.unit = unit;
    this.top = 0;
    for (const row of this.values) for (const v of row) if (v > this.top) this.top = v;
    this.draw();
  }

  /** The magnitude at a point of the plane as a part of the largest one, between the samples. */
  level(u, v) {
    const [c0, c1] = this.field.coords, a = lookup(c0, [u]), b = lookup(c1, [v]);
    const i = a.index[0], j = b.index[0], s = a.part[0], t = b.part[0], f = this.values;
    const i1 = Math.min(i + 1, c0.length - 1), j1 = Math.min(j + 1, c1.length - 1);
    const value = (f[i][j] * (1 - s) + f[i1][j] * s) * (1 - t) + (f[i][j1] * (1 - s) + f[i1][j1] * s) * t;
    return this.top > 0 ? value / this.top : 0;
  }

  /** What is under a point of the canvas (CSS pixels), or null outside the picture. */
  point(x, y) {
    const b = this.box;
    if (!b || x < b.x || x > b.x + b.w || y < b.y || y > b.y + b.h) return null;
    const u = b.u0 + (x - b.x) / b.w * (b.u1 - b.u0), v = b.v1 - (y - b.y) / b.h * (b.v1 - b.v0);
    const level = this.level(u, v);
    return { u, v, level, db: level > 0 ? 20 * Math.log10(level) : -Infinity };
  }

  /** The colours of the scale from weak to strong: from the page's surface into the blues. */
  ramp() {
    const surface = rgb(this.opts.css("--surface") || "#fff");
    const dark = 0.2126 * surface[0] + 0.7152 * surface[1] + 0.0722 * surface[2] < 128;
    return [surface, ...(dark ? [...BLUES].reverse() : BLUES)];
  }

  /** Where a magnitude (a part of the largest one) sits on the chosen scale, from 0 to 1. */
  place(level) {
    if (this.scale !== "db") return clamp(level, 0, 1);
    return level > 0 ? clamp(1 - 20 * Math.log10(level) / FLOOR_DB, 0, 1) : 0;
  }

  /** The colours of the scale in 256 steps from weak to strong, three numbers each. */
  shades() {
    const ramp = this.ramp(), out = new Uint8ClampedArray(256 * 3);
    for (let q = 0; q < 256; q++) {
      const s = q / 255 * (ramp.length - 1), k = Math.min(Math.floor(s), ramp.length - 2), f = s - k;
      for (let c = 0; c < 3; c++) out[3 * q + c] = ramp[k][c] + (ramp[k + 1][c] - ramp[k][c]) * f;
    }
    return out;
  }

  draw() {
    const cv = this.cv, wide = cv.clientWidth, dpr = window.devicePixelRatio || 1;
    if (!this.field || !wide) return;
    const [c0, c1] = this.field.coords;
    const u0 = c0[0], u1 = c0[c0.length - 1], v0 = c1[0], v1 = c1[c1.length - 1];
    const s = Math.min((wide - PAD.left - PAD.right) / (u1 - u0 || 1), TALLEST / (v1 - v0 || 1));
    const w = Math.max(1, (u1 - u0) * s), h = Math.max(1, (v1 - v0) * s), high = Math.round(h + PAD.top + PAD.bottom);
    if (cv.style.height !== `${high}px`) cv.style.height = `${high}px`;
    if (cv.width !== Math.round(wide * dpr) || cv.height !== Math.round(high * dpr)) { cv.width = Math.round(wide * dpr); cv.height = Math.round(high * dpr); }
    const box = this.box = { x: PAD.left, y: PAD.top, w, h, u0, u1, v0, v1 };
    const g = cv.getContext("2d"), css = this.opts.css, ink = css("--ink"), faint = css("--ink-2") || ink, shades = this.shades();
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, wide, high);

    // the picture: one value per pixel (at most 960 a side), looked up between the samples
    const nx = clamp(Math.round(w * dpr), 1, 960), ny = clamp(Math.round(h * dpr), 1, 960);
    const sheet = document.createElement("canvas");
    sheet.width = nx; sheet.height = ny;
    const img = g.createImageData(nx, ny);
    const a = lookup(c0, Array.from({ length: nx }, (_, i) => u0 + (i + 0.5) / nx * (u1 - u0)));
    const b = lookup(c1, Array.from({ length: ny }, (_, j) => v0 + (j + 0.5) / ny * (v1 - v0)));
    const f = this.values, top = this.top || 1, last0 = c0.length - 1, last1 = c1.length - 1;
    for (let j = 0; j < ny; j++) {
      const jj = b.index[ny - 1 - j], t = b.part[ny - 1 - j], j1 = Math.min(jj + 1, last1);
      for (let i = 0; i < nx; i++) {
        const ii = a.index[i], r = a.part[i], i1 = Math.min(ii + 1, last0);
        const value = (f[ii][jj] * (1 - r) + f[i1][jj] * r) * (1 - t) + (f[ii][j1] * (1 - r) + f[i1][j1] * r) * t;
        const q = 3 * Math.round(255 * this.place(value / top)), p = 4 * (j * nx + i);
        img.data[p] = shades[q]; img.data[p + 1] = shades[q + 1]; img.data[p + 2] = shades[q + 2]; img.data[p + 3] = 255;
      }
    }
    sheet.getContext("2d").putImageData(img, 0, 0);
    g.drawImage(sheet, box.x, box.y, w, h);

    const X = (u) => box.x + (u - u0) * s, Y = (v) => box.y + h - (v - v0) * s;
    if (this.outlines) this.drawObjects(g, X, Y, s, ink, css("--surface") || "#fff");

    // the frame and the two axes
    g.strokeStyle = faint; g.lineWidth = 1; g.globalAlpha = 0.6;
    g.strokeRect(box.x + 0.5, box.y + 0.5, w - 1, h - 1);
    g.globalAlpha = 1;
    g.font = FONT; g.fillStyle = faint; g.strokeStyle = faint;
    const marks = (lo, hi, room) => {
      const step = niceStep((hi - lo) / Math.max(2, Math.floor(room / 64)));
      const out = [];
      for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * step; v += step) out.push(Math.abs(v) < 1e-9 * step ? 0 : v);
      return out;
    };
    g.textAlign = "center"; g.textBaseline = "top";
    for (const u of marks(u0, u1, w)) {
      g.beginPath(); g.moveTo(X(u), box.y + h); g.lineTo(X(u), box.y + h + 4); g.stroke();
      g.fillText(text(u), X(u), box.y + h + 6);
    }
    const [na, nb] = this.field.axes, unit = this.unit ? ` (${this.unit})` : "";
    g.fillText(na + unit, box.x + w / 2, box.y + h + 22);
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const v of marks(v0, v1, h * 1.6)) {
      g.beginPath(); g.moveTo(box.x, Y(v)); g.lineTo(box.x - 4, Y(v)); g.stroke();
      g.fillText(text(v), box.x - 7, Y(v));
    }
    g.save();
    g.translate(12, box.y + h / 2); g.rotate(-Math.PI / 2);
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(nb + unit, 0, 0);
    g.restore();

    // the scale: weak at the bottom, strong at the top
    const bx = box.x + w + 16, bw = 12, steps = Math.max(2, Math.round(h));
    for (let k = 0; k < steps; k++) {
      const q = 3 * Math.round(255 * (1 - (k + 0.5) / steps));
      g.fillStyle = `rgb(${shades[q]},${shades[q + 1]},${shades[q + 2]})`;
      g.fillRect(bx, box.y + k * h / steps, bw, h / steps + 0.5);
    }
    g.strokeStyle = faint; g.globalAlpha = 0.6; g.strokeRect(bx + 0.5, box.y + 0.5, bw - 1, h - 1); g.globalAlpha = 1;
    g.fillStyle = faint; g.textAlign = "left"; g.textBaseline = "middle";
    const few = h < 90;
    const ticks = this.scale === "db" ? (few ? [0, -20, -40] : [0, -10, -20, -30, -40]) : (few ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1]);
    for (const v of ticks) {
      const on = this.scale === "db" ? 1 - v / FLOOR_DB : v;
      g.fillText(text(v), bx + bw + 5, clamp(box.y + h * (1 - on), box.y + 5, box.y + h - 5));
    }
    g.textAlign = "center"; g.textBaseline = "top";
    g.fillText(this.opts.captions[this.scale], bx + bw / 2 + 12, box.y + h + 22);
  }

  /**
   * The outlines of the objects over the picture: a full line for what the plane cuts, a dashed
   * one for the outline that an object beside the plane has when seen along the plane's normal.
   */
  drawObjects(g, X, Y, s, ink, surface) {
    const box = this.box, f = this.field, n = AX.indexOf(f.normal), a = AX.indexOf(f.axes[0]), b = AX.indexOf(f.axes[1]);
    if (n < 0) return;
    const tol = 1e-9 * Math.max(box.u1 - box.u0, box.v1 - box.v0);
    const trace = (sh) => {
      g.beginPath();
      if (sh.kind === "rect") g.rect(X(sh.u0), Y(sh.v1), (sh.u1 - sh.u0) * s, (sh.v1 - sh.v0) * s);
      else if (sh.kind === "circle") g.arc(X(sh.u), Y(sh.v), sh.r * s, 0, 2 * Math.PI);
      else if (sh.kind === "poly") for (const loop of sh.loops) { loop.forEach(([u, v], i) => (i ? g.lineTo(X(u), Y(v)) : g.moveTo(X(u), Y(v)))); g.closePath(); }
      else if (sh.kind === "line") { g.moveTo(X(sh.u0), Y(sh.v0)); g.lineTo(X(sh.u1), Y(sh.v1)); }
      else g.arc(X(sh.u), Y(sh.v), 2.5, 0, 2 * Math.PI);
    };
    g.save();
    g.beginPath(); g.rect(box.x, box.y, box.w, box.h); g.clip();
    for (const o of this.objects) {
      let shapes = this.opts.cutObject(o, a, b, n, f.position, tol), beside = false;
      if (!shapes.length) { shapes = this.opts.cutObject(o, a, b, n, 0.5 * (o.lo[n] + o.hi[n]), tol); beside = true; }
      for (const sh of shapes) {
        const heavy = sh.kind === "line" && !beside;
        trace(sh);
        g.setLineDash([]); g.strokeStyle = surface; g.globalAlpha = 0.55; g.lineWidth = heavy ? 4.5 : 3; g.stroke();
        g.setLineDash(beside ? [5, 4] : []); g.strokeStyle = ink; g.globalAlpha = beside ? 0.6 : 0.9; g.lineWidth = heavy ? 2.2 : 1.2; g.stroke();
      }
    }
    g.restore();
  }
}
