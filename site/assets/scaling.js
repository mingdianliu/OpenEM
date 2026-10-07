// SPDX-License-Identifier: GPL-3.0-or-later
import { frame, dot, hline, polyline, legend, decades } from "./charts.js";

await OE.ready;
const t = OE.t;
const D = await OE.load("data/scaling.json");
const C = D.cases;
const SC = { slab: "--s1", sphere: "--s2", waveguide: "--s3" };
const nameOf = (s) => t("sc." + (s === "waveguide" ? "wg" : s));
const fmt = (x, d = 2) => (x === null || x === undefined ? "-" : Number(x).toFixed(d));
const sci = (x) => (x === null || x === undefined ? "-" : Number(x).toExponential(2));
const lg = (sel, items) => document.querySelector(sel).closest("figure").querySelector(".lg").append(legend(items));
const sceneLegend = (sel) => lg(sel, Object.entries(SC).map(([s, v]) => [nameOf(s), v, true]));
const gridCases = (s) => C.filter((c) => c.scene === s && c.sweep === "grid").sort((a, b) => b.params.dl - a.params.dl);
const domCases = (s) => {
  const base = C.find((c) => c.scene === s && c.sweep === "grid" && c.params.dl === (s === "waveguide" ? 0.02 : 0.025));
  return [base, ...C.filter((c) => c.scene === s && c.sweep === "domain")]
    .map((c) => ({ ...c, size: s === "slab" ? c.params.scale : s === "sphere" ? c.params.side / 2 : c.params.length / 3 }))
    .sort((a, b) => a.size - b.size);
};
const clean = (rows) => rows.filter((c) => !c.note);

document.getElementById("setup").textContent = t("sc.setup");

// --- cost per step and throughput
{
  const f = frame({ x: [1e4, 1e9], y: [0.01, 10], xlabel: t("sc.ax.cells"), ylabel: t("sc.ax.msstep"), ytick: (v) => String(v) });
  polyline(f, [[f.X(1e6), f.Y(0.05)], [f.X(1e9), f.Y(50)]].map(([x, y]) => [x, Math.max(y, f.m.t)]), "--axis", true);
  for (const c of C) dot(f.plot, f.X(c.cells), f.Y(c.ms_per_step), 5, SC[c.scene], `${c.name}\n${c.cells.toLocaleString()} cells, ${fmt(c.ms_per_step, 3)} ms/step`);
  document.getElementById("c-step").append(f.svg); sceneLegend("#c-step");
}
{
  const f = frame({ x: [1e4, 1e9], y: [0, 40], ylog: false, yticks: [0, 10, 20, 30, 40], xlabel: t("sc.ax.cells"), ylabel: t("sc.ax.thru") });
  hline(f, f.Y(38.9), t("sc.roof"), "--ink-2");
  for (const c of C) dot(f.plot, f.X(c.cells), f.Y(c.gcells_per_s), 5, SC[c.scene], `${c.name}: ${fmt(c.gcells_per_s)} G cells/s`);
  document.getElementById("c-thru").append(f.svg); sceneLegend("#c-thru");
  const big = C.filter((c) => c.cells > 3e7);
  document.getElementById("cap-thru").insertAdjacentHTML("beforeend", " " + t("sc.cost.thru", {
    lo: fmt(Math.min(...big.map((c) => c.gcells_per_s)), 1), hi: fmt(Math.max(...big.map((c) => c.gcells_per_s)), 1) }));
}

// --- grid refinement: error and time
{
  const f = frame({ x: [0.002, 0.1], y: [1e-4, 1e-1], xlabel: t("sc.ax.dl"), ylabel: t("sc.ax.err"), xtick: (v) => String(v) });
  const g = (dl, e0, dl0, p) => e0 * (dl / dl0) ** p;
  polyline(f, [[f.X(0.003), f.Y(g(0.003, 2e-2, 0.05, 2))], [f.X(0.05), f.Y(2e-2)]], "--axis", true);
  polyline(f, [[f.X(0.005), f.Y(g(0.005, 6e-2, 0.02, 1))], [f.X(0.02), f.Y(6e-2)]], "--muted", true);
  for (const s of Object.keys(SC)) {
    const rows = gridCases(s);
    polyline(f, rows.map((c) => [f.X(c.params.dl), f.Y(c.rel_err)]), SC[s]);
    for (const c of rows) dot(f.plot, f.X(c.params.dl), f.Y(c.rel_err), 5, SC[s], `${c.name}: ${sci(c.rel_err)}`);
  }
  document.getElementById("c-err").append(f.svg); sceneLegend("#c-err");
  const o = D.convergence;
  document.getElementById("cap-err").insertAdjacentHTML("beforeend", " " + t("sc.grid.orders", {
    slab: o.slab.order.map((x) => fmt(x)).join(", "), sphere: o.sphere.order.map((x) => fmt(x)).join(", "),
    wg: o.waveguide.order.map((x) => fmt(x)).join(", ") }));
}
{
  const f = frame({ x: [0.002, 0.1], y: [0.01, 1000], xlabel: t("sc.ax.dl"), ylabel: t("sc.ax.time"), xtick: (v) => String(v), ytick: (v) => String(v) });
  polyline(f, [[f.X(0.003125), f.Y(10 * 16)], [f.X(0.00625), f.Y(10)]], "--axis", true);
  const ratios = [];
  for (const s of Object.keys(SC)) {
    const rows = gridCases(s);
    polyline(f, rows.map((c) => [f.X(c.params.dl), f.Y(Math.max(c.stepping_s, 0.011))]), SC[s]);
    for (const c of rows) dot(f.plot, f.X(c.params.dl), f.Y(Math.max(c.stepping_s, 0.011)), 5, SC[s], `${c.name}: ${fmt(c.stepping_s)} s, ${c.steps} steps`);
    const [a, b] = rows.slice(-2);
    ratios.push(`${nameOf(s)} ${t("sc.grid.ratio", { cells: fmt(b.cells / a.cells, 1), steps: fmt(b.steps / a.steps, 2), time: fmt(b.stepping_s / a.stepping_s, 1) })}`);
  }
  document.getElementById("c-time").append(f.svg); sceneLegend("#c-time");
  document.getElementById("cap-time").insertAdjacentHTML("beforeend", " " + t("sc.grid.last") + " " + ratios.join("; ") + ".");
}

// --- domain growth: steps, memory, invariance
{
  const f = frame({ x: [1, 20], y: [100, 100000], xlabel: t("sc.ax.size"), ylabel: t("sc.ax.steps"), xtick: (v) => String(v) + "x", ytick: (v) => String(v) });
  for (const s of Object.keys(SC)) {
    const rows = domCases(s);
    polyline(f, rows.map((c) => [f.X(c.size), f.Y(c.steps)]), SC[s]);
    for (const c of rows) dot(f.plot, f.X(c.size), f.Y(c.steps), 5, SC[s], `${c.name}: ${c.steps} steps`);
  }
  document.getElementById("c-steps").append(f.svg); sceneLegend("#c-steps");
}
{
  const withMem = C.filter((c) => c.peak_mem_mb);
  const f = frame({ x: [1e4, 1e10], y: [100, 100000], xlabel: t("sc.ax.cells"), ylabel: t("sc.ax.mem"), ytick: (v) => String(v) });
  const big = withMem.filter((c) => c.cells > 1e7);
  const mx = big.reduce((a, c) => a + c.cells, 0) / big.length, my = big.reduce((a, c) => a + c.peak_mem_mb * 1e6, 0) / big.length;
  const slope = big.reduce((a, c) => a + (c.cells - mx) * (c.peak_mem_mb * 1e6 - my), 0) / big.reduce((a, c) => a + (c.cells - mx) ** 2, 0);
  hline(f, f.Y(80000), t("sc.mem80"), "--ink-2");
  for (const c of withMem) dot(f.plot, f.X(c.cells), f.Y(c.peak_mem_mb), 5, SC[c.scene], `${c.name}: ${c.peak_mem_mb} MB`);
  document.getElementById("c-mem").append(f.svg); sceneLegend("#c-mem");
  document.getElementById("cap-mem").insertAdjacentHTML("beforeend", " " + t("sc.dom.mem", { b: Math.round(slope), n: Math.round(80e9 / slope / 1e6), nyi: (80e9 / slope / 1e8).toFixed(1) }));
  window.__memSlope = slope;
}
const tb = document.querySelector("#t-inv tbody");
for (const s of Object.keys(SC)) {
  const rows = clean(domCases(s));
  const v = rows.map((c) => c.value);
  const spread = (Math.max(...v) - Math.min(...v)) / Math.abs(v[0]);
  const unit = s === "sphere" ? " um^2" : "";
  tb.insertAdjacentHTML("beforeend", `<tr><td>${nameOf(s)}</td><td>${rows[0].cells.toLocaleString()} - ${rows[rows.length - 1].cells.toLocaleString()} ${t("sc.cellsword")}</td>
    <td>${fmt(Math.min(...v), 6)} - ${fmt(Math.max(...v), 6)}${unit}</td><td>${sci(spread)}</td></tr>`);
}
const s6 = C.find((c) => c.note);
if (s6) document.getElementById("note-s6").innerHTML = `<b>${t("sc.s6.h")}</b> ${t("sc.s6.text", { v: fmt(s6.value, 4) })}`;

// --- answers
{
  const g = (s) => gridCases(s);
  const last = (s) => { const [a, b] = g(s).slice(-2); return { cells: b.cells / a.cells, steps: b.steps / a.steps, time: b.stepping_s / a.stepping_s }; };
  const sl = last("slab"), sp = last("sphere"), wg = last("waveguide");
  const wgd = domCases("waveguide");
  document.getElementById("ans1").innerHTML = t("sc.ans1", {
    lo: fmt(Math.min(...C.filter((c) => c.cells > 3e7).map((c) => c.gcells_per_s)), 0),
    hi: fmt(Math.max(...C.filter((c) => c.cells > 3e7).map((c) => c.gcells_per_s)), 0),
    wgsteps: `${wgd[0].steps} - ${wgd[wgd.length - 1].steps}`, b: Math.round(window.__memSlope), n: Math.round(80e9 / window.__memSlope / 1e6), nyi: (80e9 / window.__memSlope / 1e8).toFixed(1) });
  document.getElementById("ans2").innerHTML = t("sc.ans2", {
    work: `${fmt(Math.min(sl.cells * sl.steps, sp.cells * sp.steps, wg.cells * wg.steps), 0)} - ${fmt(Math.max(sl.cells * sl.steps, sp.cells * sp.steps, wg.cells * wg.steps), 0)}`,
    time: `${fmt(Math.min(sl.time, sp.time, wg.time), 0)} - ${fmt(Math.max(sl.time, sp.time, wg.time), 0)}`,
    slab: fmt(D.convergence.slab.order.at(-1)), sphere12: D.convergence.sphere.order.slice(0, 2).map((x) => fmt(x)).join(", "),
    spherelast: fmt(D.convergence.sphere.order.at(-1)), wg: fmt(D.convergence.waveguide.order.at(-1)) });
}

// --- every run
const ta = document.querySelector("#t-all tbody");
for (const c of C) {
  ta.insertAdjacentHTML("beforeend", `<tr><td>${c.name}${c.note ? " *" : ""}</td><td>${c.cells.toLocaleString()}</td><td>${c.steps}</td>
    <td>${fmt(c.ms_per_step, 3)}</td><td>${fmt(c.gcells_per_s, 1)}</td><td>${c.peak_mem_mb ?? "-"}</td><td>${fmt(c.value, 6)}</td><td>${sci(c.rel_err)}</td></tr>`);
}
