// SPDX-License-Identifier: GPL-3.0-or-later
// The scene builder. The templates come from data/templates.json, the same file openem serve
// executes, so the code shown here is exactly what the local interface would run.
import { el, frame, linScale, polyline, legend } from "./charts.js";
import { diverging } from "./fdtd2d.js";

await OE.ready;
const t = OE.t;
const T = await OE.load("data/templates.json");
let current = "slab";
const values = {};
for (const [name, tp] of Object.entries(T)) values[name] = Object.fromEntries(tp.params.map((p) => [p.name, p.default]));

// Python repr of a value: floats keep a decimal point, booleans are True / False.
const py = (v) => (typeof v === "boolean" ? (v ? "True" : "False") : Number.isInteger(v) ? v.toFixed(1) : String(v));
const render = (name) => T[name].code.replace(/\{(\w+)\}/g, (_, k) => py(values[name][k])) + T[name].tail;

// Cell-count estimate, 12 PML layers on each absorbing face (the Tidy3D default).
function cells(name) {
  const v = values[name], r = (x) => Math.round(x / v.dl);
  if (name === "slab") return r(0.5) ** 2 * (r(v.thickness + 3 * v.wavelength) + 24);
  if (name === "waveguide") return (r(v.length) + 24) * (r(v.width + 1.5 * v.wavelength) + 24) * (r(v.height + 1.5 * v.wavelength) + 24);
  return (r(2 * v.radius + 1.6 * v.wavelength) + 24) ** 3;
}

function preview(name) {
  const v = values[name], W = 320, H = 200, svg = el("svg", { viewBox: `0 0 ${W} ${H}` });
  const defs = el("defs");
  const pat = el("pattern", { id: "hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
  pat.append(el("rect", { width: 6, height: 6, style: "fill:var(--surface-2)" }), el("line", { x1: 0, y1: 0, x2: 0, y2: 6, style: "stroke:var(--axis)", "stroke-width": 2 }));
  defs.append(pat); svg.append(defs);
  let sx, sz, struct = [], src = [], mons = [], pmlX = true;
  const box = (x, y, w, h, style) => el("rect", { x, y, width: w, height: h, style });
  if (name === "slab") {
    sz = v.thickness + 3 * v.wavelength; sx = Math.max(0.5, sz * 0.45); pmlX = false;
    const X = linScale(-sx / 2, sx / 2, 20, W - 20), Z = linScale(-sz / 2, sz / 2, H - 20, 20);
    struct.push(box(20, Z(v.thickness / 2), W - 40, Z(-v.thickness / 2) - Z(v.thickness / 2), "fill:var(--s1);opacity:.55"));
    src.push([20, Z(-v.thickness / 2 - v.wavelength), W - 20]);
    mons.push([20, Z(v.thickness / 2 + 0.5 * v.wavelength), W - 20], [20, Z(-v.thickness / 2 - 1.2 * v.wavelength), W - 20]);
  } else if (name === "waveguide") {
    sx = v.length; sz = v.width + 1.5 * v.wavelength;
    const X = linScale(-sx / 2, sx / 2, 20, W - 20), Y = linScale(-sz / 2, sz / 2, H - 20, 20);
    struct.push(box(20, Y(v.width / 2), W - 40, Y(-v.width / 2) - Y(v.width / 2), "fill:var(--s1);opacity:.55"));
    src.push(["v", X(-sx / 2 + 0.3), Y(-sz / 2 + 0.25), Y(sz / 2 - 0.25)]);
    mons.push(["v", X(sx / 2 - 0.3), Y(-sz / 2 + 0.25), Y(sz / 2 - 0.25)]);
  } else {
    const tfsf = 2 * v.radius + 0.4 * v.wavelength, bx = tfsf + 0.2 * v.wavelength;
    sx = sz = bx + 1.0 * v.wavelength;
    const X = linScale(-sx / 2, sx / 2, 60, H + 40), Z = linScale(-sz / 2, sz / 2, H - 20, 20);
    struct.push(el("circle", { cx: X(0), cy: Z(0), r: X(v.radius) - X(0), style: "fill:var(--s1);opacity:.55" }));
    src.push(["box", X(-tfsf / 2), Z(tfsf / 2), X(tfsf / 2) - X(-tfsf / 2), Z(-tfsf / 2) - Z(tfsf / 2)]);
    mons.push(["box", X(-bx / 2), Z(bx / 2), X(bx / 2) - X(-bx / 2), Z(-bx / 2) - Z(bx / 2)]);
  }
  const x0 = name === "sphere" ? 60 : 20, x1 = name === "sphere" ? H + 40 : W - 20;
  svg.append(box(x0, 20, x1 - x0, H - 40, "fill:var(--surface-2);stroke:var(--axis)"));
  const p = 10;     // the PML band, drawn at a fixed width
  if (pmlX || name === "sphere") { svg.append(box(x0, 20, p, H - 40, "fill:url(#hatch)"), box(x1 - p, 20, p, H - 40, "fill:url(#hatch)")); }
  svg.append(box(x0, 20, x1 - x0, p, "fill:url(#hatch)"), box(x0, H - 20 - p, x1 - x0, p, "fill:url(#hatch)"));
  struct.forEach((s) => svg.append(s));
  const ln = (a, color, dash) => {
    if (a[0] === "v") return el("line", { x1: a[1], x2: a[1], y1: a[2], y2: a[3], style: `stroke:var(${color})`, "stroke-width": 2.5, ...(dash ? { "stroke-dasharray": "4 3" } : {}) });
    if (a[0] === "box") return el("rect", { x: a[1], y: a[2], width: a[3], height: a[4], fill: "none", style: `stroke:var(${color})`, "stroke-width": 2, ...(dash ? { "stroke-dasharray": "4 3" } : {}) });
    return el("line", { x1: a[0], x2: a[2], y1: a[1], y2: a[1], style: `stroke:var(${color})`, "stroke-width": 2.5, ...(dash ? { "stroke-dasharray": "4 3" } : {}) });
  };
  src.forEach((s) => svg.append(ln(s, "--s2", false)));
  mons.forEach((m) => svg.append(ln(m, "--s3", true)));
  const pv = document.getElementById("preview"); pv.innerHTML = ""; pv.append(svg);
}

function form(name) {
  const box = document.getElementById("params"); box.innerHTML = "";
  document.getElementById("t-desc").textContent = t(`b.desc.${name}`);
  for (const p of T[name].params) {
    const wrap = document.createElement("div"); wrap.className = "param";
    const label = t(`b.p.${name}.${p.name}`) !== `b.p.${name}.${p.name}` ? t(`b.p.${name}.${p.name}`) : t(`b.p.${p.name}`);
    if (p.type === "bool") {
      wrap.innerHTML = `<label><span>${label}</span><input type="checkbox" ${values[name][p.name] ? "checked" : ""}></label>`;
      wrap.querySelector("input").addEventListener("change", (e) => { values[name][p.name] = e.target.checked; update(); });
    } else {
      wrap.innerHTML = `<label><span>${label}</span><span class="muted">${p.unit}</span></label>
        <div class="inputs"><input type="range" min="${p.min}" max="${p.max}" step="${p.step}" value="${values[name][p.name]}">
        <input type="number" min="${p.min}" max="${p.max}" step="${p.step}" value="${values[name][p.name]}"></div>`;
      const [rg, nb] = wrap.querySelectorAll("input");
      const set = (v) => { v = Math.min(p.max, Math.max(p.min, Number(v))); if (!Number.isFinite(v)) return; values[name][p.name] = v; rg.value = v; nb.value = v; update(); };
      rg.addEventListener("input", (e) => set(e.target.value));
      nb.addEventListener("change", (e) => set(e.target.value));
    }
    box.append(wrap);
  }
}

function update() {
  document.getElementById("code").textContent = render(current);
  const n = cells(current);
  document.getElementById("cells").textContent = n.toLocaleString();
  document.getElementById("cells-warn").classList.toggle("hide", n <= 5e7);
  document.getElementById("run").disabled = n > 5e7;
  preview(current);
}

function select(name) {
  current = name;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.t === name));
  form(name); update();
  document.getElementById("out").classList.add("hide");
}
document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => select(b.dataset.t)));
document.getElementById("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(render(current)); document.getElementById("copy").textContent = t("b.copied"); }
  catch (e) { document.getElementById("copy").textContent = t("b.copyfail"); }
  setTimeout(() => { document.getElementById("copy").textContent = t("b.copy"); }, 1500);
});
select("slab");

// --- local mode: only when this page is served by openem serve
let local = false;
if (["127.0.0.1", "localhost"].includes(location.hostname)) {
  try { local = (await (await fetch("/api/health")).json()).ok === true; } catch (e) { local = false; }
}
document.getElementById("local-on").classList.toggle("hide", !local);
document.getElementById("local-off").classList.toggle("hide", local);

let lastField = null, fieldView = "re";
document.querySelectorAll("[data-fv]").forEach((b) => b.addEventListener("click", () => {
  fieldView = b.dataset.fv; document.querySelectorAll("[data-fv]").forEach((x) => x.classList.toggle("on", x === b));
  if (lastField) drawField(lastField);
}));

function drawField(f) {
  const a = f[fieldView], nx = a.length, ny = a[0].length;
  const cv = document.getElementById("field-canvas"); cv.width = nx; cv.height = ny;
  const ctx = cv.getContext("2d"), img = ctx.createImageData(nx, ny);
  let m = 0; for (const row of a) for (const v of row) m = Math.max(m, Math.abs(v));
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const v = a[i][ny - 1 - j] / (m || 1);
    const [r, g, b] = fieldView === "re" ? diverging(v) : [255 * (1 - v * 0.9), 255 * (1 - v * 0.75), 255 * (1 - v * 0.35)];
    const p = 4 * (j * nx + i); img.data[p] = r; img.data[p + 1] = g; img.data[p + 2] = b; img.data[p + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  cv.style.aspectRatio = `${nx} / ${ny}`;
  document.getElementById("field-info").textContent = `${f.component}, ${f.axes.join("-")} ${t("b.out.plane")}`;
}

function drawSpectra(spectra) {
  const names = Object.keys(spectra), all = names.flatMap((k) => spectra[k].value);
  const wl = spectra[names[0]].wavelength_um;
  const lo = Math.min(...wl), hi = Math.max(...wl), vmax = Math.max(...all) * 1.1 || 1;
  const ticks = [lo, (lo + hi) / 2, hi].map((v) => +v.toFixed(3));
  const f = frame({ x: [lo, hi], xlog: false, xticks: ticks, y: [0, vmax], ylog: false,
    yticks: [0, vmax / 2, vmax].map((v) => +v.toPrecision(2)), xlabel: t("b.out.wl"), ylabel: t("b.out.val") });
  const X = f.X;
  const colors = ["--s1", "--s2", "--s3"];
  names.forEach((k, i) => polyline(f, spectra[k].wavelength_um.map((w, j) => [X(w), f.Y(spectra[k].value[j])]), colors[i]));
  const sp = document.getElementById("spec"); sp.innerHTML = ""; sp.append(f.svg);
  const lgd = document.getElementById("spec-legend"); lgd.innerHTML = ""; lgd.append(legend(names.map((k, i) => [t(`b.mon.${k}`), colors[i]])));
}

document.getElementById("run").addEventListener("click", async () => {
  const status = document.getElementById("run-status");
  status.textContent = t("b.run.sent");
  const r = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ template: current, params: values[current] }) });
  const j = await r.json();
  if (!r.ok) { status.textContent = j.error; return; }
  const t0 = Date.now();
  for (;;) {
    await new Promise((res) => setTimeout(res, 1000));
    const s = await (await fetch(`/api/result/${j.job}`)).json();
    if (s.state === "done") {
      status.textContent = t("b.run.done", { cells: s.cells.toLocaleString(), s: s.seconds });
      document.getElementById("out").classList.remove("hide");
      drawSpectra(s.spectra); lastField = s.field; drawField(s.field);
      return;
    }
    if (s.state === "error") { status.textContent = s.error; return; }
    status.textContent = t("b.run.wait", { s: Math.round((Date.now() - t0) / 1000) });
  }
});
