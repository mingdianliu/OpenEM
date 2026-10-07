// SPDX-License-Identifier: GPL-3.0-or-later
import { FDTD2D, diverging } from "./fdtd2d.js";

const NX = 240, NY = 160;
const sim = new FDTD2D(NX, NY, { courant: 0.5 });
const canvas = document.getElementById("fdtd-canvas");
const ctx = canvas.getContext("2d");
const off = document.createElement("canvas");
off.width = NX; off.height = NY;
const octx = off.getContext("2d");
const img = octx.createImageData(NX, NY);

const ui = (id) => document.getElementById(id);
const state = { running: true, perFrame: 4, gain: 1, brushEps: 4, tool: "paint", lastPeak: 1e-6,
  updates: 0, t0: performance.now(), rate: 0 };

function preset(name) {
  sim.clearMaterials();
  sim.clearFields();
  const s = sim.source, cy = Math.floor(NY / 2);
  s.kind = "point"; s.x = 60; s.y = cy;
  if (name === "slab") {
    s.kind = "plane"; s.x = 40;
    sim.fillRect(120, 0, 150, NY - 1, 4);
  } else if (name === "lens") {
    s.kind = "plane"; s.x = 40;
    sim.paint(110, cy, 34, 2.4);
  } else if (name === "waveguide") {
    s.x = 40;
    sim.fillRect(30, cy - 4, NX - 1, cy + 4, 6);
  } else if (name === "slit") {
    s.kind = "plane"; s.x = 40;
    sim.fillRect(100, 0, 103, NY - 1, "pec");
    sim.fillRect(100, cy - 22, 103, cy - 16, 1);
    sim.fillRect(100, cy + 16, 103, cy + 22, 1);
  } else if (name === "crystal") {
    s.x = 40;
    for (let j = 22; j < NY - 20; j += 10) {
      for (let i = 60; i < NX - 22; i += 10) {
        if (Math.abs(j - cy) < 3) continue;          // one missing row: a line-defect waveguide
        sim.paint(i, j, 2, 8.9);
      }
    }
  } else {
    s.x = Math.floor(NX / 2);
  }
  sim.rebuild();
  readControls();
}

function readControls() {
  sim.source.ppw = Number(ui("ppw").value);
  sim.source.wave = ui("wave").value;
  ui("ppw-v").textContent = ui("ppw").value;
  const S = Number(ui("courant").value);
  if (Math.abs(S - sim.S) > 1e-9) sim.setCourant(S);
  ui("courant-v").textContent = S.toFixed(3);
  ui("courant-warn").classList.toggle("hide", S <= Math.SQRT1_2 + 1e-9);
  const b = ui("boundary").value;
  if (b !== sim.boundary) sim.setBoundary(b);
  state.perFrame = Number(ui("speed").value);
  state.brushEps = ui("brush").value === "pec" ? "pec" : Number(ui("brush").value);
}

function draw() {
  const peak = sim.peak();
  const blown = !Number.isFinite(peak);
  ui("blowup").classList.toggle("hide", !blown);
  if (!blown) state.lastPeak = Math.max(peak, state.lastPeak * 0.985, 1e-9);
  const scale = state.gain / state.lastPeak;
  const d = img.data, { ez, eps, pec } = sim;
  for (let k = 0, p = 0; k < ez.length; k++, p += 4) {
    let [r, g, b] = blown ? [120, 120, 120] : diverging(ez[k] * scale);
    if (pec[k]) { r = g = b = 20; } else if (eps[k] > 1) {
      const a = Math.min(0.45, 0.08 + (eps[k] - 1) * 0.05);   // material shows as a grey veil
      r = r * (1 - a) + 90 * a; g = g * (1 - a) + 90 * a; b = b * (1 - a) + 90 * a;
    }
    d[p] = r; d[p + 1] = g; d[p + 2] = b; d[p + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  // Absorbing layer outline and source marker.
  const sx = canvas.width / NX, sy = canvas.height / NY;
  if (sim.boundary === "absorb") {
    ctx.strokeStyle = "rgba(0,0,0,0.35)"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
    ctx.strokeRect(sim.npml * sx, sim.npml * sy, (NX - 2 * sim.npml) * sx, (NY - 2 * sim.npml) * sy);
    ctx.setLineDash([]);
  }
  ctx.fillStyle = "rgba(0,0,0,0.75)";
  if (sim.source.kind === "plane") ctx.fillRect(sim.source.x * sx - 1, sim.npml * sy, 2, (NY - 2 * sim.npml) * sy);
  else { ctx.beginPath(); ctx.arc((sim.source.x + 0.5) * sx, (sim.source.y + 0.5) * sy, 4, 0, 2 * Math.PI); ctx.fill(); }
  ui("stepcount").textContent = sim.step_.toLocaleString();
  ui("rate").textContent = state.rate ? (state.rate / 1e6).toFixed(0) : "-";
}

function frame() {
  if (state.running) {
    const t = performance.now();
    sim.step(state.perFrame);
    state.updates += state.perFrame * NX * NY;
    const dt = (t - state.t0) / 1000;
    if (dt > 1) { state.rate = state.updates / dt; state.updates = 0; state.t0 = t; }
  }
  draw();
  requestAnimationFrame(frame);
}

function gridPoint(ev) {
  const r = canvas.getBoundingClientRect();
  return [Math.floor(((ev.clientX - r.left) / r.width) * NX), Math.floor(((ev.clientY - r.top) / r.height) * NY)];
}

let painting = false;
canvas.addEventListener("pointerdown", (ev) => {
  const [i, j] = gridPoint(ev);
  if (state.tool === "source") { sim.source.kind = "point"; sim.source.x = i; sim.source.y = j; return; }
  painting = true; canvas.setPointerCapture(ev.pointerId);
  sim.paint(i, j, 4, ev.shiftKey ? 1 : state.brushEps); sim.rebuild();
});
canvas.addEventListener("pointermove", (ev) => {
  if (!painting) return;
  const [i, j] = gridPoint(ev);
  sim.paint(i, j, 4, ev.shiftKey ? 1 : state.brushEps); sim.rebuild();
});
canvas.addEventListener("pointerup", () => { painting = false; });

for (const id of ["ppw", "courant", "boundary", "speed", "brush", "wave"]) ui(id).addEventListener("input", readControls);
ui("preset").addEventListener("change", (e) => preset(e.target.value));
ui("play").addEventListener("click", () => {
  state.running = !state.running;
  ui("play").textContent = OE.t(state.running ? "learn.pause" : "learn.play");
});
ui("step1").addEventListener("click", () => { state.running = false; sim.step(1); ui("play").textContent = OE.t("learn.play"); });
ui("reset").addEventListener("click", () => { sim.clearFields(); state.lastPeak = 1e-6; });
ui("gain").addEventListener("input", (e) => { state.gain = Number(e.target.value); });
document.querySelectorAll("[data-tool]").forEach((b) => b.addEventListener("click", () => {
  state.tool = b.dataset.tool;
  document.querySelectorAll("[data-tool]").forEach((x) => x.classList.toggle("on", x === b));
}));
// The "try this" buttons set the controls to a state that shows one effect.
document.querySelectorAll("[data-try]").forEach((b) => b.addEventListener("click", () => {
  const k = b.dataset.try;
  if (k === "courant") { preset("empty"); ui("courant").value = "0.72"; }
  if (k === "dispersion") { preset("empty"); ui("courant").value = "0.5"; ui("ppw").value = "5"; }
  if (k === "boundary") { preset("empty"); ui("boundary").value = "pec"; ui("wave").value = "pulse"; }
  if (k === "crystal") { ui("preset").value = "crystal"; preset("crystal"); }
  readControls(); sim.clearFields(); state.lastPeak = 1e-6; state.running = true;
  ui("play").textContent = OE.t("learn.pause");
  canvas.scrollIntoView({ behavior: "smooth", block: "center" });
}));

await OE.ready;
ui("play").textContent = OE.t("learn.pause");
preset("lens");
ui("preset").value = "lens";
requestAnimationFrame(frame);
