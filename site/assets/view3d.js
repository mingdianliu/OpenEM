// SPDX-License-Identifier: GPL-3.0-or-later
// The model of the chat page in three dimensions, drawn with WebGL and nothing else: the objects of
// a description with its ports, sources and monitors inside the frame of the domain. It reads the
// drawing data the cut viewer of chat.js reads, and it can open the model along one axis at the
// position of that viewer's cut: the section it shows there is the cut of the other viewer.
//
// Everything is drawn in coordinates scaled to a sphere of radius 1 around the centre of the domain
// with its absorbing layers, so that the numbers stay small whatever the unit of the description.

const FOV = 30 * Math.PI / 180;
const HALF_PI = Math.PI / 2;
/** Normal axis of a cut -> [a, b, n], the two axes drawn across and up in the cut viewer, then n. */
const PLANE = [[1, 2, 0], [0, 2, 1], [0, 1, 2]];
const ROUND = 48;                       // straight pieces of a circle
const SMOOTH = 0.9;                     // two sides that turn by less (the cosine of the angle) make a curve

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const mix = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);
const axisVec = (d, s = 1) => [d === 0 ? s : 0, d === 1 ? s : 0, d === 2 ? s : 0];

function multiply(a, b) {                // 4 x 4 matrices, column after column
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    out[c * 4 + r] = s;
  }
  return out;
}

const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
/** A colour of the style sheet as three numbers from 0 to 1. */
function rgb(color) {
  probe.clearRect(0, 0, 1, 1);
  probe.fillStyle = "#000"; probe.fillStyle = color;
  probe.fillRect(0, 0, 1, 1);
  const d = probe.getImageData(0, 0, 1, 1).data;
  return [d[0] / 255, d[1] / 255, d[2] / 255];
}

/**
 * The triangles that fill closed outlines, as triples of points. What lies inside an odd number of
 * the outlines is filled, so an outline within another is a hole in it. The area is cut into strips
 * at the heights of all corners: between two of them it is a row of trapezoids.
 */
function fillOutlines(loops) {
  const heights = [...new Set(loops.flat().map((p) => p[1]))].sort((a, b) => a - b);
  const sides = loops.flatMap((pts) => pts.map((p, i) => [p, pts[(i + 1) % pts.length]]));
  const at = ([p, q], v) => p[0] + (v - p[1]) / (q[1] - p[1]) * (q[0] - p[0]);
  const out = [];
  for (let k = 0; k + 1 < heights.length; k++) {
    const low = heights[k], high = heights[k + 1], mid = (low + high) / 2;
    const ends = sides.filter(([p, q]) => (p[1] > mid) !== (q[1] > mid)).map((s) => [at(s, low), at(s, high)])
      .sort((a, b) => a[0] + a[1] - b[0] - b[1]);
    for (let i = 0; i + 1 < ends.length; i += 2) {
      const [[a, d], [b, c]] = [ends[i], ends[i + 1]];
      if (b > a) out.push([[a, low], [b, low], [c, high]]);
      if (c > d) out.push([[a, low], [c, high], [d, high]]);
    }
  }
  return out;
}

/** Triangles with a normal at every corner. */
class Faces {
  constructor() { this.p = []; this.n = []; }
  get count() { return this.p.length / 3; }
  tri(a, b, c, na, nb = na, nc = na) { this.p.push(...a, ...b, ...c); this.n.push(...na, ...nb, ...nc); }
  quad(a, b, c, d, n) { this.tri(a, b, c, n); this.tri(a, c, d, n); }
}

/** Straight lines, each as two triangles that the shader widens on the screen. */
class Lines {
  constructor() { this.a = []; this.b = []; this.t = []; }
  get count() { return this.t.length / 2; }
  seg(p, q) {
    for (const [along, side] of [[0, -1], [0, 1], [1, 1], [0, -1], [1, 1], [1, -1]]) {
      this.a.push(...p); this.b.push(...q); this.t.push(along, side);
    }
  }
  loop(pts) { pts.forEach((p, i) => this.seg(p, pts[(i + 1) % pts.length])); }
}

// --- the shapes of a description, as faces and as the edges that outline them ---------------------

function boxShape(lo, hi, faces, edges, tol = 0) {
  const flat = [0, 1, 2].map((d) => hi[d] - lo[d] <= tol);
  const corner = (i, j, k) => [i ? hi[0] : lo[0], j ? hi[1] : lo[1], k ? hi[2] : lo[2]];
  const at = (d, s, u, v) => { const ijk = [0, 0, 0]; ijk[d] = s; ijk[(d + 1) % 3] = u; ijk[(d + 2) % 3] = v; return corner(...ijk); };
  for (let d = 0; d < 3; d++) {
    if (flat[(d + 1) % 3] || flat[(d + 2) % 3]) continue;      // no face across this axis
    for (const s of flat[d] ? [0] : [0, 1]) {
      faces.quad(at(d, s, 0, 0), at(d, s, 1, 0), at(d, s, 1, 1), at(d, s, 0, 1), axisVec(d, s ? 1 : -1));
    }
  }
  for (let d = 0; d < 3; d++) {
    if (flat[d]) continue;
    for (const u of flat[(d + 1) % 3] ? [0] : [0, 1]) for (const v of flat[(d + 2) % 3] ? [0] : [0, 1]) {
      edges.seg(at(d, 0, u, v), at(d, 1, u, v));
    }
  }
  return flat.filter(Boolean).length;                           // 2: a wire, 3: a point
}

function sphereShape(c, r, faces) {
  const rows = ROUND / 2, at = (i, j) => {
    const th = Math.PI * i / rows, ph = 2 * Math.PI * j / ROUND;
    const n = [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
    return [n.map((x, d) => c[d] + r * x), n];
  };
  for (let i = 0; i < rows; i++) for (let j = 0; j < ROUND; j++) {
    const [p00, n00] = at(i, j), [p10, n10] = at(i + 1, j), [p11, n11] = at(i + 1, j + 1), [p01, n01] = at(i, j + 1);
    if (i > 0) faces.tri(p00, p10, p01, n00, n10, n01);
    if (i < rows - 1) faces.tri(p10, p11, p01, n10, n11, n01);
  }
}

function cylinderShape(c, r, length, w, faces, edges) {
  const a = (w + 1) % 3, b = (w + 2) % 3, half = length / 2;
  const ring = (side) => [...Array(ROUND).keys()].map((i) => {
    const ph = 2 * Math.PI * i / ROUND, p = [0, 0, 0];
    p[a] = c[a] + r * Math.cos(ph); p[b] = c[b] + r * Math.sin(ph); p[w] = c[w] + side * half;
    return p;
  });
  const radial = (p) => { const n = [0, 0, 0]; n[a] = (p[a] - c[a]) / r; n[b] = (p[b] - c[b]) / r; return n; };
  const low = ring(-1), high = ring(1);
  for (const [pts, side] of length > 0 ? [[low, -1], [high, 1]] : [[low, 1]]) {
    const mid = [...c]; mid[w] = pts[0][w];
    pts.forEach((p, i) => faces.tri(mid, p, pts[(i + 1) % ROUND], axisVec(w, side)));
    edges.loop(pts);
  }
  if (length > 0) low.forEach((p, i) => {
    const j = (i + 1) % ROUND;
    faces.tri(p, low[j], high[j], radial(p), radial(low[j]), radial(high[j]));
    faces.tri(p, high[j], high[i], radial(p), radial(high[j]), radial(high[i]));
  });
}

/** A polygon in the plane of the two axes other than w (in the order of x, y, z), from r0 to r1 along
 * w. The first outline is its rim, the others are holes. */
function prismShape(loops, r0, r1, w, faces, edges) {
  const [p, q] = [0, 1, 2].filter((d) => d !== w);
  const lift = (v, at) => { const out = [0, 0, 0]; out[p] = v[0]; out[q] = v[1]; out[w] = at; return out; };
  const tris = fillOutlines(loops);
  for (const [at, side] of r1 > r0 ? [[r0, -1], [r1, 1]] : [[r0, 1]]) {
    for (const tri of tris) faces.tri(...tri.map((v) => lift(v, at)), axisVec(w, side));
    for (const loop of loops) edges.loop(loop.map((v) => lift(v, at)));
  }
  if (r1 <= r0) return;
  for (const loop of loops) loop.forEach((v, i) => {
    const n = loop.length, u = loop[(i + 1) % n], before = loop[(i + n - 1) % n];
    const normal = [0, 0, 0], len = Math.hypot(u[0] - v[0], u[1] - v[1]) || 1;
    normal[p] = (u[1] - v[1]) / len; normal[q] = -(u[0] - v[0]) / len;
    faces.quad(lift(v, r0), lift(u, r0), lift(u, r1), lift(v, r1), normal);
    // an upright edge only where the outline turns a corner: a curve of many short sides has none
    const l0 = Math.hypot(v[0] - before[0], v[1] - before[1]) || 1;
    const bend = ((v[0] - before[0]) * (u[0] - v[0]) + (v[1] - before[1]) * (u[1] - v[1])) / (l0 * len);
    if (bend < SMOOTH) edges.seg(lift(v, r0), lift(v, r1));
  });
}

/** A closed surface of triangles: smooth where its triangles bend little, an edge where they fold. */
function surfaceShape(points, triangles, faces, edges) {
  const less = (a, b) => a.map((x, d) => x - b[d]);
  const area = triangles.map(([i, j, k]) => cross(less(points[j], points[i]), less(points[k], points[i])));
  const unit = area.map((v) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l); });
  const around = points.map(() => []), beside = new Map();
  triangles.forEach((tri, t) => tri.forEach((i, c) => {
    const j = tri[(c + 1) % 3], key = i < j ? `${i} ${j}` : `${j} ${i}`;
    around[i].push(t);
    if (beside.has(key)) { if (dot(unit[t], unit[beside.get(key)]) < SMOOTH) edges.seg(points[i], points[j]); }
    else beside.set(key, t);
  }));
  triangles.forEach((tri, t) => faces.tri(...tri.map((i) => points[i]), ...tri.map((i) => {
    const sum = [0, 0, 0];
    for (const s of around[i]) if (dot(unit[s], unit[t]) >= SMOOTH) area[s].forEach((x, d) => { sum[d] += x; });
    return sum;
  })));
}

// --- WebGL ------------------------------------------------------------------------------------------

const FACE_VS = `
attribute vec3 aPos; attribute vec3 aNormal;
uniform mat4 uMVP;
varying vec3 vPos; varying vec3 vNormal;
void main() { vPos = aPos; vNormal = aNormal; gl_Position = uMVP * vec4(aPos, 1.0); }`;

const PRECISION = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif`;

const FACE_FS = `${PRECISION}
uniform vec4 uColor; uniform vec3 uEye; uniform vec4 uClip; uniform float uLit;
varying vec3 vPos; varying vec3 vNormal;
void main() {
  if (dot(vec4(vPos, 1.0), uClip) > 0.0) discard;
  float light = 1.0;
  if (uLit > 0.5) {
    vec3 n = normalize(vNormal);
    light = (0.6 + 0.4 * abs(dot(n, normalize(uEye - vPos)))) * (0.94 + 0.06 * n.z);
  }
  gl_FragColor = vec4(uColor.rgb * light, uColor.a);
}`;

const LINE_VS = `
attribute vec3 aA; attribute vec3 aB; attribute vec2 aT;
uniform mat4 uMVP; uniform vec2 uView; uniform float uWidth; uniform float uNear;
varying float vAlong; varying vec3 vPos;
void main() {
  vec4 a = uMVP * vec4(aA, 1.0), b = uMVP * vec4(aB, 1.0);
  vec3 pa = aA, pb = aB;
  if (a.w < uNear && b.w > uNear) { float t = (uNear - a.w) / (b.w - a.w); a = mix(a, b, t); pa = mix(aA, aB, t); }
  else if (b.w < uNear && a.w > uNear) { float t = (uNear - b.w) / (a.w - b.w); b = mix(b, a, t); pb = mix(aB, aA, t); }
  vec2 sa = a.xy / a.w * uView * 0.5, sb = b.xy / b.w * uView * 0.5;
  vec2 d = sb - sa;
  float len = length(d);
  vec2 n = len > 1e-6 ? vec2(-d.y, d.x) / len : vec2(0.0, 1.0);
  vec4 p = mix(a, b, aT.x);
  p.xy += n * aT.y * uWidth / uView * p.w;
  vAlong = aT.x * len; vPos = mix(pa, pb, aT.x);
  gl_Position = p;
}`;

const LINE_FS = `${PRECISION}
uniform vec4 uColor; uniform vec2 uDash; uniform vec4 uClip;
varying float vAlong; varying vec3 vPos;
void main() {
  if (dot(vec4(vPos, 1.0), uClip) > 0.0) discard;
  if (uDash.x > 0.0 && mod(vAlong, uDash.x) > uDash.y) discard;
  gl_FragColor = uColor;
}`;

const NO_CLIP = [0, 0, 0, -1];

export class View3D {
  /**
   * @param canvas   the canvas the model is drawn on
   * @param overlay  a canvas of the same place above it, for the names and the axes
   * @param opts     css(name): a value of the style sheet; element: the colour of the lumped elements;
   *                 cutObject(o, a, b, n, pos, tol): what an object leaves on a cut; onHover(item or null)
   */
  constructor(canvas, overlay, opts) {
    this.cv = canvas; this.ov = overlay; this.opts = opts;
    this.pv = null; this.grid = true; this.cut = null; this.hot = 0; this.caption = "";
    this.cam = { az: -1.05, el: 0.5, dist: 4, target: [0, 0, 0] };
    this.drag = null; this.pending = 0;
    this.gl = canvas.getContext("webgl", { antialias: true, alpha: false });
    this.ok = !!this.gl;
    if (!this.ok) return;
    const gl = this.gl;
    this.faceProg = this.program(FACE_VS, FACE_FS, ["aPos", "aNormal"], ["uMVP", "uColor", "uEye", "uClip", "uLit"]);
    this.lineProg = this.program(LINE_VS, LINE_FS, ["aA", "aB", "aT"], ["uMVP", "uView", "uWidth", "uNear", "uColor", "uDash", "uClip"]);
    this.buf = { model: this.buffers(), cut: this.buffers() };
    this.pickTarget = null;
    gl.enable(gl.DEPTH_TEST);
    this.listen();
  }

  program(vs, fs, attributes, uniforms) {
    const gl = this.gl, prog = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, source); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(prog, sh);
    }
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    const out = { prog };
    for (const name of attributes) out[name] = gl.getAttribLocation(prog, name);
    for (const name of uniforms) out[name] = gl.getUniformLocation(prog, name);
    return out;
  }

  buffers() {
    const gl = this.gl;
    return { p: gl.createBuffer(), n: gl.createBuffer(), a: gl.createBuffer(), b: gl.createBuffer(), t: gl.createBuffer() };
  }

  upload(to, faces, lines) {
    const gl = this.gl;
    for (const [buffer, data] of [[to.p, faces.p], [to.n, faces.n], [to.a, lines.a], [to.b, lines.b], [to.t, lines.t]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
    }
  }

  listen() {
    const cv = this.cv;
    cv.addEventListener("contextmenu", (e) => e.preventDefault());
    // the wheel zooms, and so does a pinch (which arrives as a wheel with the Ctrl key, in finer steps)
    cv.addEventListener("wheel", (e) => {
      if (!this.pv) return;
      e.preventDefault();
      this.zoom(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : e.ctrlKey ? 0.01 : 0.002)));
    }, { passive: false });
    cv.addEventListener("pointerdown", (e) => {
      if (!this.pv) return;
      this.drag = { x: e.clientX, y: e.clientY, move: e.button !== 0 || e.shiftKey };
      cv.setPointerCapture(e.pointerId); cv.classList.add("drag");
    });
    cv.addEventListener("pointermove", (e) => {
      if (!this.pv) return;
      if (!this.drag) { this.pickSoon(e.offsetX, e.offsetY); return; }
      const dx = e.clientX - this.drag.x, dy = e.clientY - this.drag.y;
      this.drag.x = e.clientX; this.drag.y = e.clientY;
      if (this.drag.move) {
        const { r, u } = this.basis(), k = 2 * this.cam.dist * Math.tan(FOV / 2) / cv.clientHeight;
        this.cam.target = this.cam.target.map((x, d) => x - r[d] * dx * k + u[d] * dy * k);
      } else {
        this.cam.az -= dx * 0.008;
        this.cam.el = clamp(this.cam.el + dy * 0.008, -HALF_PI, HALF_PI);
      }
      this.draw();
    });
    const end = () => { this.drag = null; cv.classList.remove("drag"); };
    cv.addEventListener("pointerup", end);
    cv.addEventListener("pointercancel", end);
    cv.addEventListener("pointerleave", () => this.point(0));
    cv.addEventListener("dblclick", () => this.fit());
    new ResizeObserver(() => this.draw()).observe(cv);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (this.pv) { this.build(); this.draw(); } });
  }

  // --- the camera -----------------------------------------------------------------------------------

  /** The directions to the right, up and back of the picture, and where the eye is. */
  basis() {
    const { az, el, dist, target } = this.cam;
    const b = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
    const r = [-Math.sin(az), Math.cos(az), 0], u = cross(b, r);
    return { r, u, b, eye: target.map((x, d) => x + dist * b[d]) };
  }

  matrices() {
    const { r, u, b, eye } = this.basis(), aspect = this.cv.clientWidth / this.cv.clientHeight;
    const away = Math.hypot(...eye), near = Math.max(away - 1.05, 0.01), far = away + 1.05, f = 1 / Math.tan(FOV / 2);
    const view = new Float32Array([r[0], u[0], b[0], 0, r[1], u[1], b[1], 0, r[2], u[2], b[2], 0,
      -dot(r, eye), -dot(u, eye), -dot(b, eye), 1]);
    const proj = new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1,
      0, 0, 2 * far * near / (near - far), 0]);
    return { mvp: multiply(proj, view), eye, r, u, b, near };
  }

  /** The distance at which the whole domain is in the picture; its absorbing layers may reach beyond. */
  whole() {
    const aspect = this.cv.clientWidth / Math.max(this.cv.clientHeight, 1) || 1;      // 1 while it is not shown
    return 1.04 * (this.reach || 1) / Math.sin(Math.min(FOV, 2 * Math.atan(Math.tan(FOV / 2) * aspect)) / 2);
  }

  fit() { this.cam.target = [0, 0, 0]; this.cam.dist = this.whole(); this.draw(); }

  zoom(f) {
    const whole = this.whole();
    this.cam.dist = clamp(this.cam.dist / f, 0.04 * whole, 6 * whole);
    this.draw();
  }

  /** Look from a named side: "iso", "top" (x across, y up), "front" (x across, z up), "side" (y across, z up). */
  look(from) {
    const [az, el] = { iso: [-1.05, 0.5], top: [-HALF_PI, HALF_PI], front: [-HALF_PI, 0], side: [0, 0] }[from];
    this.cam.az = az; this.cam.el = el;
    this.fit();
  }

  // --- the scene ------------------------------------------------------------------------------------

  /** @param pv      the drawing data of a description (openem.ui.studio.preview)
   *  @param colors  material of a dielectric -> its colour in the legend */
  set(pv, colors) {
    this.pv = pv; this.colors = colors; this.hot = 0;
    if (!this.ok || !pv) return;
    const lo = [0, 1, 2].map((d) => pv.lines["xyz"[d]][0] - pv.absorber["xyz"[d]][0]);
    const hi = [0, 1, 2].map((d) => { const l = pv.lines["xyz"[d]]; return l[l.length - 1] + pv.absorber["xyz"[d]][1]; });
    this.centre = lo.map((x, d) => (x + hi[d]) / 2);
    this.scale = Math.hypot(...hi.map((x, d) => x - lo[d])) / 2 || 1;
    // the radius of the domain without its absorbing layers, in the coordinates of the drawing
    this.reach = Math.hypot(...[0, 1, 2].map((d) => { const l = pv.lines["xyz"[d]]; return l[l.length - 1] - l[0]; })) / 2 / this.scale;
    this.build();
  }

  /** A point of the description in the coordinates of the drawing. */
  to(p) { return p.map((x, d) => (x - this.centre[d]) / this.scale); }

  build() {
    const pv = this.pv, css = this.opts.css, to = (p) => this.to(p);
    const ink = rgb(css("--ink")), surface = rgb(css("--surface")), port = rgb(css("--s2")), mon = rgb(css("--good"));
    const accent = rgb(css("--accent")), axis = rgb(css("--axis"));
    this.tone = { ink, surface, port, mon, accent, axis, back: rgb(css("--surface-2")), metal: mix(ink, surface, 0.25) };
    const faces = new Faces(), lines = new Lines();
    this.solids = []; this.strokes = []; this.items = [null]; this.labels = [];
    const tol = 1e-9 * this.scale;
    const solid = (first, more) => { if (faces.count > first) this.solids.push({ first, count: faces.count - first, lit: true, clip: true, ...more }); };
    const stroke = (first, more) => { if (lines.count > first) this.strokes.push({ first, count: lines.count - first, alpha: 1, width: 1.2, clip: false, ...more }); };
    const item = (info) => { this.items.push(info); return this.items.length - 1; };

    // the objects: a conductor is solid, a dielectric lets the conductors inside it show
    pv.objects.forEach((o, index) => {
      const f0 = faces.count, l0 = lines.count, w = "xyz".indexOf(o.axis);
      let thin = 0;
      if (o.shape === "box") thin = boxShape(to(o.lo), to(o.hi), faces, lines, tol / this.scale);
      else if (o.shape === "sphere") sphereShape(to(o.center), o.radius / this.scale, faces);
      else if (o.shape === "cylinder") cylinderShape(to(o.center), o.radius / this.scale, o.length / this.scale, w, faces, lines);
      else if (o.shape === "mesh") surfaceShape(o.vertices.map(to), o.faces, faces, lines);
      else {
        const [p, q] = [0, 1, 2].filter((d) => d !== w), along = (x, d) => (x - this.centre[d]) / this.scale;
        prismShape([o.vertices, ...(o.holes || [])].map((loop) => loop.map((v) => [along(v[0], p), along(v[1], q)])),
          along(o.range[0], w), along(o.range[1], w), w, faces, lines);
      }
      const id = item({ kind: "object", object: o, index });
      const color = o.metal ? this.tone.metal : rgb(this.colors(o.material));
      const centre = to(o.lo.map((x, d) => (x + o.hi[d]) / 2));
      solid(f0, { color, alpha: o.metal ? 1 : 0.38, id, centre });
      stroke(l0, { color: o.metal ? ink : mix(color, ink, 0.35), width: thin >= 2 ? 3 : 1.2, clip: true, id });
    });

    /** An arrow from a point along a direction, as long as the direction says. */
    const arrow = (from, way) => {
      const tip = from.map((x, k) => x + way[k]), size = Math.hypot(...way) || 1, d = way.findIndex((x) => x !== 0);
      const side = cross(way, axisVec((d + 1) % 3)), len = Math.hypot(...side) || 1;
      lines.seg(from, tip);
      for (const s of [-1, 1]) lines.seg(tip, tip.map((x, k) => x - 0.04 * way[k] / size + s * 0.018 * side[k] / len));
    };

    // the lumped elements and the ports: a sheet or a block between two conductors, or a line. A wave
    // port is the plane across its guide, with an arrow into the structure
    const part = rgb(this.opts.element);
    for (const [p, kind, color, text] of [...pv.elements.map((e) => [e, "element", part, this.opts.element]),
      ...pv.ports.map((e) => [e, "port", port, css("--s2")])]) {
      const f0 = faces.count, l0 = lines.count;
      const lo = p.center.map((x, d) => x - p.size[d] / 2), hi = p.center.map((x, d) => x + p.size[d] / 2);
      const thin = boxShape(to(lo), to(hi), faces, lines, tol / this.scale);
      const id = item({ kind, [kind]: p });
      solid(f0, { color, alpha: 0.55, id, centre: to(p.center) });
      if (p.type === "wave") arrow(to(p.center), axisVec(p.size.indexOf(0), p.direction === "-" ? -0.14 : 0.14));
      stroke(l0, { color, width: thin >= 2 ? 4 : 1.6, clip: true, id });
      this.labels.push({ at: to(hi), text: p.name, color: text });
    }

    // the sources: a dipole is a small ball, a plane wave its plane across the domain and an arrow
    const dom = [0, 1, 2].map((d) => { const l = pv.lines["xyz"[d]]; return [l[0], l[l.length - 1]]; });
    const across = (d, at) => {
      const a = (d + 1) % 3, b = (d + 2) % 3, corner = (i, j) => { const p = [0, 0, 0]; p[d] = at; p[a] = dom[a][i]; p[b] = dom[b][j]; return to(p); };
      return [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)];
    };
    for (const src of pv.sources) {
      const f0 = faces.count, l0 = lines.count, id = item({ kind: "source", source: src });
      if (src.type === "dipole") {
        sphereShape(to(src.center), 0.012, faces);
        solid(f0, { color: port, alpha: 1, id, centre: to(src.center) });
        continue;
      }
      const d = "xyz".indexOf(src.axis);
      let plane;
      if (src.box) {                      // a wave that fills a box only: its edges, the arrow on the side where it enters
        const [lo, hi] = [-0.5, 0.5].map((f) => src.box.center.map((x, i) => x + f * src.box.size[i]));
        boxShape(to(lo), to(hi), new Faces(), lines, tol / this.scale);
        const a = (d + 1) % 3, b = (d + 2) % 3, start = src.direction === "-" ? hi : lo;
        plane = [0, 1, 2, 3].map((i) => { const p = [...start]; if (i === 1 || i === 2) p[a] = (start === lo ? hi : lo)[a]; if (i > 1) p[b] = (start === lo ? hi : lo)[b]; return to(p); });
      } else { plane = across(d, src.position); lines.loop(plane); }
      stroke(l0, { color: port, width: 2.2 });
      const l1 = lines.count, th = (src.angle || 0) * Math.PI / 180, way = axisVec(d, (src.direction === "-" ? -1 : 1) * Math.cos(th));
      if (typeof src.towards === "number") {                 // in degrees, from the first axis across the wave
        const turn = src.towards * Math.PI / 180, [u, v] = [0, 1, 2].filter((i) => i !== d);
        way[u] = Math.sin(th) * Math.cos(turn); way[v] = Math.sin(th) * Math.sin(turn);
      } else if (src.towards) way["xyz".indexOf(src.towards)] = Math.sin(th);
      arrow(src.type === "gaussian_beam" ? to(src.center) : mix(plane[0], plane[2], 0.5), way.map((x) => 0.16 * x));
      stroke(l1, { color: port, width: 2.5 });
    }

    // the monitors: dashed outlines
    for (const m of pv.monitors) {
      const l0 = lines.count, id = item({ kind: "monitor", monitor: m });
      if (m.type === "diffraction") lines.loop(across("xyz".indexOf(m.axis), m.position));
      else if (m.center && m.size) {
        const none = new Faces();
        boxShape(to(m.center.map((x, d) => x - m.size[d] / 2)), to(m.center.map((x, d) => x + m.size[d] / 2)), none, lines, tol / this.scale);
      }
      stroke(l0, { color: mon, width: 1.8, dash: [9, 5], id });
    }

    // the domain: its frame, the absorbing layers around it, and what its sides are
    const none = new Faces(), l0 = lines.count, dlo = to(dom.map((x) => x[0])), dhi = to(dom.map((x) => x[1]));
    boxShape(dlo, dhi, none, lines);
    stroke(l0, { color: ink, alpha: 0.55, width: 1 });
    const l1 = lines.count;
    boxShape([0, 1, 2].map((d) => dlo[d] - pv.absorber["xyz"[d]][0] / this.scale), [0, 1, 2].map((d) => dhi[d] + pv.absorber["xyz"[d]][1] / this.scale), none, lines);
    stroke(l1, { color: axis, alpha: 0.9, width: 1 });
    const bnd = pv.description.boundaries;
    this.walls = [];                                   // per axis and side: the mesh lines on that side of the domain
    for (let d = 0; d < 3; d++) for (const s of [0, 1]) {
      const kind = bnd["xyz"[d]][s], plane = across(d, dom[d][s]);
      if (kind === "periodic") { const l = lines.count; lines.loop(plane); stroke(l, { color: accent, width: 1.6, dash: [7, 5] }); }
      else if (kind === "pec" || kind === "pmc") {     // a conducting wall: a sheet with a heavy rim
        const f = faces.count, l = lines.count;
        faces.quad(...plane, axisVec(d, s ? 1 : -1));
        solid(f, { color: ink, alpha: 0.12, clip: false, lit: false, centre: mix(plane[0], plane[2], 0.5) });
        lines.loop(plane); stroke(l, { color: ink, width: 2.6 });
      }
      const l = lines.count, a = (d + 1) % 3, b = (d + 2) % 3;
      for (const [along, other] of [[a, b], [b, a]]) for (const x of pv.lines["xyz"[along]]) {
        const p = [0, 0, 0], q = [0, 0, 0];
        p[d] = q[d] = dom[d][s]; p[along] = q[along] = x; p[other] = dom[other][0]; q[other] = dom[other][1];
        lines.seg(to(p), to(q));
      }
      this.walls.push({ axis: d, side: s, first: l, count: lines.count - l });
    }
    this.upload(this.buf.model, faces, lines);
    this.buildCut();
  }

  /** Open the model across an axis (0, 1, 2) at a position, or close it again with null. */
  setCut(axis, pos) {
    this.cut = axis === null ? null : { axis, pos };
    if (this.pv && this.ok) { this.buildCut(); this.draw(); }
  }

  /** The section: what every object leaves on the cut, drawn the way the cut viewer draws it. */
  buildCut() {
    const faces = new Faces(), lines = new Lines();
    this.caps = []; this.capStrokes = []; this.cutFrame = null; this.cutGrid = null;
    if (this.cut) {
      const pv = this.pv, [a, b, n] = PLANE[this.cut.axis], pos = this.cut.pos, tol = 1e-9 * this.scale;
      const at = (u, v) => { const p = [0, 0, 0]; p[a] = u; p[b] = v; p[n] = pos; return this.to(p); };
      const normal = axisVec(n);
      pv.objects.forEach((o, index) => {
        const color = o.metal ? this.tone.ink : rgb(this.colors(o.material));
        for (const sh of this.opts.cutObject(o, a, b, n, pos, tol)) {
          const f0 = faces.count, l0 = lines.count;
          if (sh.kind === "rect") faces.quad(at(sh.u0, sh.v0), at(sh.u1, sh.v0), at(sh.u1, sh.v1), at(sh.u0, sh.v1), normal);
          else if (sh.kind === "circle") for (let i = 0; i < ROUND; i++) {
            const p0 = 2 * Math.PI * i / ROUND, p1 = 2 * Math.PI * (i + 1) / ROUND;
            faces.tri(at(sh.u, sh.v), at(sh.u + sh.r * Math.cos(p0), sh.v + sh.r * Math.sin(p0)), at(sh.u + sh.r * Math.cos(p1), sh.v + sh.r * Math.sin(p1)), normal);
          } else if (sh.kind === "poly") {
            for (const tri of fillOutlines(sh.loops)) faces.tri(...tri.map((v) => at(...v)), normal);
          } else if (sh.kind === "line") lines.seg(at(sh.u0, sh.v0), at(sh.u1, sh.v1));
          const id = index + 1;                    // the objects come first in this.items
          if (faces.count > f0) this.caps.push({ first: f0, count: faces.count - f0, id, back: !sh.flat,
            color: o.metal ? color : mix(this.tone.surface, color, 0.4), alpha: sh.flat ? 0.5 : 1,
            over: o.metal && !sh.flat ? mix(this.tone.surface, color, 0.8) : null });
          if (lines.count > l0) this.capStrokes.push({ first: l0, count: lines.count - l0, color, alpha: 1, width: 3 });
        }
      });
      const la = pv.lines["xyz"[a]], lb = pv.lines["xyz"[b]], l0 = lines.count;
      lines.loop([at(la[0], lb[0]), at(la[la.length - 1], lb[0]), at(la[la.length - 1], lb[lb.length - 1]), at(la[0], lb[lb.length - 1])]);
      this.cutFrame = { first: l0, count: lines.count - l0, color: this.tone.accent, alpha: 1, width: 1.6 };
      const l1 = lines.count;
      for (const u of la) lines.seg(at(u, lb[0]), at(u, lb[lb.length - 1]));
      for (const v of lb) lines.seg(at(la[0], v), at(la[la.length - 1], v));
      this.cutGrid = { first: l1, count: lines.count - l1, color: this.tone.ink, alpha: 0.3, width: 0.7 };
    }
    this.upload(this.buf.cut, faces, lines);
  }

  // --- drawing --------------------------------------------------------------------------------------

  /** The half of the model between the eye and the cut is left out: (normal, -offset), or none. */
  clipPlane(eye) {
    if (!this.cut) return NO_CLIP;
    const n = this.cut.axis, at = (this.cut.pos - this.centre[n]) / this.scale, s = eye[n] >= at ? 1 : -1;
    const plane = [0, 0, 0, -s * at - 1e-5];
    plane[n] = s;
    return plane;
  }

  useFaces(buf, m, lit = true) {
    const gl = this.gl, P = this.faceProg;
    gl.useProgram(P.prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.p); gl.enableVertexAttribArray(P.aPos); gl.vertexAttribPointer(P.aPos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.n); gl.enableVertexAttribArray(P.aNormal); gl.vertexAttribPointer(P.aNormal, 3, gl.FLOAT, false, 0, 0);
    gl.uniformMatrix4fv(P.uMVP, false, m.mvp); gl.uniform3fv(P.uEye, m.eye); gl.uniform1f(P.uLit, lit ? 1 : 0);
  }

  useLines(buf, m) {
    const gl = this.gl, P = this.lineProg;
    gl.useProgram(P.prog);
    for (const [loc, b, size] of [[P.aA, buf.a, 3], [P.aB, buf.b, 3], [P.aT, buf.t, 2]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    }
    gl.uniformMatrix4fv(P.uMVP, false, m.mvp); gl.uniform1f(P.uNear, m.near);
    gl.uniform2f(P.uView, gl.drawingBufferWidth, gl.drawingBufferHeight);
  }

  face(g, clip, color = g.color, alpha = g.alpha) {
    const gl = this.gl, P = this.faceProg;
    gl.uniform4f(P.uColor, color[0], color[1], color[2], alpha);
    gl.uniform4fv(P.uClip, g.clip ? clip : NO_CLIP);
    gl.drawArrays(gl.TRIANGLES, g.first, g.count);
  }

  line(g, clip, dpr) {
    const gl = this.gl, P = this.lineProg;
    gl.uniform4f(P.uColor, g.color[0], g.color[1], g.color[2], g.alpha);
    gl.uniform1f(P.uWidth, g.width * dpr);
    gl.uniform2f(P.uDash, g.dash ? g.dash[0] * dpr : 0, g.dash ? g.dash[1] * dpr : 0);
    gl.uniform4fv(P.uClip, g.clip ? clip : NO_CLIP);
    gl.drawArrays(gl.TRIANGLES, g.first, g.count);
  }

  size() {
    const cv = this.cv, w = cv.clientWidth, h = cv.clientHeight, dpr = window.devicePixelRatio || 1;
    if (!w || !h) return null;
    for (const c of [cv, this.ov]) {
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    }
    return { w, h, dpr };
  }

  draw() {
    if (!this.ok) return;
    const dim = this.size();
    if (!dim) return;
    const gl = this.gl, g2 = this.ov.getContext("2d");
    g2.setTransform(dim.dpr, 0, 0, dim.dpr, 0, 0);
    g2.clearRect(0, 0, dim.w, dim.h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
    const back = this.pv ? this.tone.surface : rgb(this.opts.css("--surface"));
    gl.clearColor(back[0], back[1], back[2], 1);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.pv) return;
    const m = this.matrices(), clip = this.clipPlane(m.eye), hot = this.hot;
    const shade = (g) => (hot && g.id === hot ? mix(g.color, this.tone.accent, 0.45) : g.color);

    // what cannot be seen through, a little behind its own outlines
    gl.disable(gl.BLEND); gl.depthFunc(gl.LESS);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
    this.useFaces(this.buf.model, m);
    for (const g of this.solids) if (g.alpha >= 1) this.face(g, clip, shade(g));
    gl.disable(gl.POLYGON_OFFSET_FILL);

    // the section, one object over the other in their order, whatever lies beyond it
    if (this.caps.length) {
      gl.depthFunc(gl.ALWAYS); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      this.useFaces(this.buf.cut, m, false);
      for (const g of this.caps) {
        const c = { ...g, clip: false };
        if (g.back) this.face(c, clip, this.tone.surface, 1);
        this.face(c, clip, hot && g.id === hot ? mix(g.over || g.color, this.tone.accent, 0.45) : g.over || g.color, g.alpha);
      }
      gl.disable(gl.BLEND);
    }
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    this.useLines(this.buf.model, m);
    for (const g of this.strokes) this.line(hot && g.id === hot ? { ...g, color: this.tone.accent, width: g.width + 1 } : g, clip, dim.dpr);
    if (this.cut) {
      this.useLines(this.buf.cut, m);
      for (const g of this.capStrokes) this.line(g, clip, dim.dpr);
      this.line(this.cutFrame, clip, dim.dpr);
    }

    // what can be seen through, the farthest first, its far sides before its near sides
    gl.depthMask(false);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(2, 2);
    gl.enable(gl.CULL_FACE);
    this.useFaces(this.buf.model, m);
    const far = (g) => Math.hypot(...g.centre.map((x, d) => x - m.eye[d]));
    const clear = this.solids.filter((g) => g.alpha < 1).sort((p, q) => far(q) - far(p));
    for (const g of clear) {
      gl.uniform1f(this.faceProg.uLit, g.lit ? 1 : 0);
      for (const side of [gl.FRONT, gl.BACK]) { gl.cullFace(side); this.face(g, clip, shade(g)); }
    }
    gl.disable(gl.CULL_FACE); gl.disable(gl.POLYGON_OFFSET_FILL);

    // the mesh lines: on the cut when the model is open, else on the three far sides of the domain
    if (this.grid && !this.pv.report.solver) {       // finite elements have no lines
      if (this.cut) { this.useLines(this.buf.cut, m); this.line(this.cutGrid, clip, dim.dpr); }
      else {
        this.useLines(this.buf.model, m);
        for (const wall of this.walls) {
          const here = wall.side ? 1 : -1, middle = (this.pv.lines["xyz"[wall.axis]][0] + this.pv.lines["xyz"[wall.axis]].slice(-1)[0]) / 2;
          const eyeSide = m.eye[wall.axis] * this.scale + this.centre[wall.axis] >= middle ? 1 : -1;
          if (here !== eyeSide) this.line({ ...wall, color: this.tone.ink, alpha: 0.22, width: 0.7 }, clip, dim.dpr);
        }
      }
    }
    gl.depthMask(true); gl.disable(gl.BLEND);
    this.annotate(g2, m, dim, clip);
  }

  /** Where a point of the drawing lands on the canvas, or null when it is behind the eye. */
  project(m, p, dim) {
    const e = m.mvp, x = e[0] * p[0] + e[4] * p[1] + e[8] * p[2] + e[12], y = e[1] * p[0] + e[5] * p[1] + e[9] * p[2] + e[13];
    const w = e[3] * p[0] + e[7] * p[1] + e[11] * p[2] + e[15];
    return w > 1e-6 ? [(x / w * 0.5 + 0.5) * dim.w, (0.5 - y / w * 0.5) * dim.h] : null;
  }

  /** The names of the ports, the three axes in a corner, and the caption. */
  annotate(g, m, dim, clip) {
    const css = this.opts.css, surface = css("--surface");
    g.font = "600 12px system-ui, sans-serif"; g.textBaseline = "bottom"; g.textAlign = "left"; g.lineJoin = "round";
    for (const label of this.labels) {
      if (dot(label.at, clip) + clip[3] > 0) continue;            // in the half that is left out
      const at = this.project(m, label.at, dim);
      if (!at) continue;
      g.lineWidth = 3; g.strokeStyle = surface; g.strokeText(label.text, at[0] + 6, at[1] - 4);
      g.fillStyle = label.color; g.fillText(label.text, at[0] + 6, at[1] - 4);
    }
    const x0 = 46, y0 = dim.h - 44, len = 28, ink = css("--ink"), colors = [css("--s2"), css("--good"), css("--s1")];
    const arms = [0, 1, 2].map((d) => ({ d, x: m.r[d], y: m.u[d], z: m.b[d] })).sort((p, q) => p.z - q.z);
    g.textAlign = "center"; g.textBaseline = "middle"; g.lineWidth = 2; g.font = "600 12px system-ui, sans-serif";
    for (const arm of arms) {
      g.strokeStyle = colors[arm.d]; g.fillStyle = colors[arm.d];
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x0 + len * arm.x, y0 - len * arm.y); g.stroke();
      g.fillText("xyz"[arm.d], x0 + (len + 9) * arm.x, y0 - (len + 9) * arm.y);
    }
    g.fillStyle = ink; g.beginPath(); g.arc(x0, y0, 2, 0, 2 * Math.PI); g.fill();
    if (this.caption) {
      g.font = "12px system-ui, sans-serif"; g.fillStyle = css("--ink-2"); g.textAlign = "right"; g.textBaseline = "top";
      g.fillText(this.caption, dim.w - 8, 8);
    }
  }

  // --- what the pointer is on ------------------------------------------------------------------------

  pickSoon(x, y) {
    this.at = [x, y];
    if (this.pending) return;
    this.pending = requestAnimationFrame(() => { this.pending = 0; this.point(this.pick(...this.at)); });
  }

  point(id) {
    if (id === this.hot) return;
    this.hot = id;
    this.opts.onHover(id ? this.items[id] : null);
    this.draw();
  }

  /** The thing under a place of the canvas: every solid is drawn once more, in a colour that is its number. */
  pick(x, y) {
    const gl = this.gl, dim = this.size();
    if (!dim || !this.pv) return 0;
    const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    if (!this.pickTarget || this.pickTarget.w !== w || this.pickTarget.h !== h) {
      if (this.pickTarget) { gl.deleteFramebuffer(this.pickTarget.fb); gl.deleteTexture(this.pickTarget.tex); gl.deleteRenderbuffer(this.pickTarget.depth); }
      const fb = gl.createFramebuffer(), tex = gl.createTexture(), depth = gl.createRenderbuffer();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
      this.pickTarget = { fb, tex, depth, w, h };
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickTarget.fb);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 1); gl.depthMask(true); gl.disable(gl.BLEND);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const m = this.matrices(), clip = this.clipPlane(m.eye);
    const number = (id) => [(id & 255) / 255, ((id >> 8) & 255) / 255, 0];
    gl.depthFunc(gl.LESS);
    this.useFaces(this.buf.model, m, false);
    for (const solid of [false, true]) {          // a conductor inside a dielectric is seen through it: it wins
      if (solid) gl.clear(gl.DEPTH_BUFFER_BIT);
      for (const g of this.solids) if (g.id && (g.alpha >= 1) === solid) this.face(g, clip, number(g.id), 1);
    }
    if (this.caps.length) {
      gl.depthFunc(gl.ALWAYS);
      this.useFaces(this.buf.cut, m, false);
      for (const g of this.caps) this.face({ ...g, clip: false }, clip, number(g.id), 1);
    }
    const px = new Uint8Array(4);
    gl.readPixels(Math.round(x * dim.dpr), h - 1 - Math.round(y * dim.dpr), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.depthFunc(gl.LESS);
    const id = px[0] + (px[1] << 8);
    return id < this.items.length ? id : 0;
  }
}
