// SPDX-License-Identifier: GPL-3.0-or-later
import { frame, dot, ring, hline, polyline, legend } from "./charts.js";

await OE.ready;
const t = OE.t;
const D = await OE.load("data/scaling.json");
const C = D.cases;
const SC = { slab: "--s1", sphere: "--s2", waveguide: "--s3" };
const nameOf = (s) => t("sc." + (s === "waveguide" ? "wg" : s));
const fmt = (x, d = 2) => (x === null || x === undefined ? "-" : Number(x).toFixed(d));
const append = (id, html) => document.getElementById(id).insertAdjacentHTML("beforeend", t("sc.gap") + html);
const rng = (a, b) => `${a}${t("sc.to")}${b}`;
const pct = (x) => (x >= 0 ? "+" : "") + fmt(x, 3);
const sci = (x) => (x === null || x === undefined ? "-" : Number(x).toExponential(1));
const fig = (id) => document.getElementById(id).closest("figure");
const lg = (id, items) => fig(id).querySelector(".lg")?.append(legend(items));
const sceneItems = () => Object.entries(SC).map(([s, v]) => [nameOf(s), v, true]);
const sp = (c) => (c.params.subpixel ? 1 : 0);
const grid = (s, k) => C.filter((c) => c.scene === s && c.sweep === "grid" && sp(c) === k).sort((a, b) => b.params.dl - a.params.dl);
const dom = (s) => {
  const base = C.find((c) => c.scene === s && c.sweep === "grid" && sp(c) === 0 && c.params.dl === (s === "waveguide" ? 0.02 : 0.025));
  return [base, ...C.filter((c) => c.scene === s && c.sweep === "domain")]
    .map((c) => ({ ...c, size: s === "slab" ? c.params.scale : s === "sphere" ? c.params.side / 2 : c.params.length / 3 }))
    .sort((a, b) => a.size - b.size);
};
const spread = (v) => (Math.max(...v) - Math.min(...v)) / Math.abs(v[0]);
const conv = D.convergence;
const DL_TICKS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1];

// ---- finer grid: error and time
{
  const f = frame({ x: [0.002, 0.1], xticks: DL_TICKS, y: [1e-6, 1], xlabel: t("sc.ax.dl"), ylabel: t("sc.ax.err"), xtick: (v) => String(v) });
  const guide = (p, e0, d0, d1) => polyline(f, [[f.X(d1), f.Y(e0 * (d1 / d0) ** p)], [f.X(d0), f.Y(e0)]], "--axis", true);
  guide(2, 3e-3, 0.05, 0.003125); guide(1, 3e-1, 0.05, 0.003125);
  for (const s of Object.keys(SC)) {
    for (const k of [0, 1]) {
      const rows = grid(s, k);
      polyline(f, rows.map((c) => [f.X(c.params.dl), f.Y(c.rel_err)]), SC[s], k === 0);
      for (const c of rows) {
        dot(f.plot, f.X(c.params.dl), f.Y(c.rel_err), 4.5, SC[s], `${c.name}: OpenEM ${sci(c.rel_err)}`);
        if (c.cloud) ring(f.plot, f.X(c.params.dl) + 6, f.Y(c.cloud.rel_err), 4, SC[s], `${c.name}: cloud ${sci(c.cloud.rel_err)}`);
      }
    }
  }
  document.getElementById("c-err").append(f.svg);
  lg("c-err", [...sceneItems(), [t("sc.lg.sp1"), "--ink-2"], [t("sc.lg.sp0"), "--muted"], [t("sc.lg.cloud"), "--surface-2", true]]);
  append("cap-err", t("sc.grid.orders2", {
    s1: conv.slab_sp1.order.map((x) => fmt(x)).join(", "), s0: conv.slab_sp0.order.map((x) => fmt(x)).join(", "),
    p1: conv.sphere_sp1.self_order.map((x) => fmt(x)).join(", "), p0: conv.sphere_sp0.self_order.map((x) => fmt(x)).join(", "),
    w1: conv.waveguide_sp1.self_order.map((x) => fmt(x)).join(", "), w0: conv.waveguide_sp0.self_order.map((x) => fmt(x)).join(", ") }));
}
const lastHalving = (s) => { const [a, b] = grid(s, 1).slice(-2); return { cells: b.cells / a.cells, steps: b.steps / a.steps, time: b.stepping_s / a.stepping_s }; };
{
  const f = frame({ x: [0.002, 0.1], xticks: DL_TICKS, y: [0.01, 1000], xlabel: t("sc.ax.dl"), ylabel: t("sc.ax.time"), xtick: (v) => String(v), ytick: (v) => String(v) });
  polyline(f, [[f.X(0.003125), f.Y(10 * 16)], [f.X(0.00625), f.Y(10)]], "--axis", true);
  const parts = [];
  for (const s of Object.keys(SC)) {
    const rows = grid(s, 1);
    polyline(f, rows.map((c) => [f.X(c.params.dl), f.Y(Math.max(c.stepping_s, 0.011))]), SC[s]);
    for (const c of rows) dot(f.plot, f.X(c.params.dl), f.Y(Math.max(c.stepping_s, 0.011)), 5, SC[s], `${c.name}: ${fmt(c.stepping_s)} s, ${c.steps} steps`);
    const r = lastHalving(s);
    parts.push(t("sc.grid.ratio", { name: nameOf(s), cells: fmt(r.cells, 1), steps: fmt(r.steps, 2), time: fmt(r.time, 1) }));
  }
  document.getElementById("c-time").append(f.svg); lg("c-time", sceneItems());
  append("cap-time", t("sc.grid.last", { parts: parts.join(t("sc.sep")) }));
}

// ---- bigger domain: steps, invariance
{
  const f = frame({ x: [1, 20], y: [100, 100000], xlabel: t("sc.ax.size"), ylabel: t("sc.ax.steps"), xtick: (v) => String(v) + "x", ytick: (v) => String(v) });
  for (const s of Object.keys(SC)) {
    const rows = dom(s);
    polyline(f, rows.map((c) => [f.X(c.size), f.Y(c.steps)]), SC[s]);
    for (const c of rows) dot(f.plot, f.X(c.size), f.Y(c.steps), 5, SC[s], `${c.name}: ${c.steps} steps`);
  }
  document.getElementById("c-steps").append(f.svg); lg("c-steps", sceneItems());
}
const tb = document.querySelector("#t-inv tbody");
const inv = {};
for (const s of Object.keys(SC)) {
  const rows = dom(s);
  const kept = rows.filter((c) => !c.note);
  const v = kept.map((c) => c.value), cv = kept.filter((c) => c.cloud).map((c) => c.cloud.value);
  inv[s] = { ours: spread(v), cloud: spread(cv) };
  tb.insertAdjacentHTML("beforeend", `<tr><td>${nameOf(s)}${kept.length < rows.length ? " *" : ""}</td><td>${rng(rows[0].cells.toLocaleString(), rows.at(-1).cells.toLocaleString())} ${t("sc.cellsword")}</td>
    <td>${rng(fmt(Math.min(...v), 6), fmt(Math.max(...v), 6))}</td><td>${sci(inv[s].ours)}</td><td>${sci(inv[s].cloud)}</td></tr>`);
}

// ---- cost per step and memory
{
  const f = frame({ x: [1e4, 1e9], y: [0.01, 10], xlabel: t("sc.ax.cells"), ylabel: t("sc.ax.msstep"), ytick: (v) => String(v) });
  polyline(f, [[f.X(1e6), f.Y(0.05)], [f.X(2e8), f.Y(10)]], "--axis", true);
  for (const c of C) dot(f.plot, f.X(c.cells), f.Y(c.ms_per_step), 5, SC[c.scene], `${c.name}\n${c.cells.toLocaleString()} cells, ${fmt(c.ms_per_step, 3)} ms/step`);
  document.getElementById("c-step").append(f.svg); lg("c-step", sceneItems());
}
const withMem = C.filter((c) => c.peak_mem_mb);
const big = withMem.filter((c) => c.cells > 1e7);
const mx = big.reduce((a, c) => a + c.cells, 0) / big.length, my = big.reduce((a, c) => a + c.peak_mem_mb * 1e6, 0) / big.length;
const memSlope = big.reduce((a, c) => a + (c.cells - mx) * (c.peak_mem_mb * 1e6 - my), 0) / big.reduce((a, c) => a + (c.cells - mx) ** 2, 0);
{
  const f = frame({ x: [1e4, 1e10], y: [100, 100000], xlabel: t("sc.ax.cells"), ylabel: t("sc.ax.mem"), ytick: (v) => String(v) });
  hline(f, f.Y(80000), t("sc.mem80"), "--ink-2");
  for (const c of withMem) dot(f.plot, f.X(c.cells), f.Y(c.peak_mem_mb), 5, SC[c.scene], `${c.name}: ${c.peak_mem_mb} MB`);
  document.getElementById("c-mem").append(f.svg); lg("c-mem", sceneItems());
  append("cap-mem", t("sc.dom.mem", { b: Math.round(memSlope), n: Math.round(80e9 / memSlope / 1e6), nyi: (80e9 / memSlope / 1e8).toFixed(1) }));
}

// ---- cloud: stepping time and ratio
const withCloud = C.filter((c) => c.cloud);
{
  const f = frame({ x: [1e4, 1e9], y: [0.01, 100], xlabel: t("sc.ax.cells"), ylabel: t("sc.ax.time"), ytick: (v) => String(v) });
  for (const c of withCloud) {
    dot(f.plot, f.X(c.cells), f.Y(Math.max(c.stepping_s, 0.011)), 4.5, SC[c.scene], `${c.name}: OpenEM ${fmt(c.stepping_s)} s`);
    ring(f.plot, f.X(c.cells), f.Y(Math.max(c.cloud.stepping_s, 0.011)), 4.5, SC[c.scene], `${c.name}: cloud ${fmt(c.cloud.stepping_s)} s`);
  }
  document.getElementById("c-cloud").append(f.svg);
  lg("c-cloud", [...sceneItems(), [t("sc.lg.openem"), "--ink-2", true], [t("sc.lg.cloud"), "--surface-2", true]]);
}
// Per step: 3 of the runs stop at a different step on the cloud, so total times are not comparable there.
const perStep = (c) => (c.stepping_s / c.steps) / (c.cloud.stepping_s / c.cloud.steps);
{
  const f = frame({ x: [1e4, 1e9], y: [0.1, 10], xlabel: t("sc.ax.cells"), ylabel: t("sc.ax.ratio"), ytick: (v) => String(v) });
  hline(f, f.Y(1), t("sc.same"), "--axis", "start");
  for (const c of withCloud) dot(f.plot, f.X(c.cells), f.Y(perStep(c)), 5, SC[c.scene], `${c.name}: ${fmt(perStep(c))}`);
  document.getElementById("c-ratio").append(f.svg);
}
const small = withCloud.filter((c) => c.cells < 1e7).map(perStep);
const large = withCloud.filter((c) => c.cells > 3e7).map(perStep);
const cloudBig = withCloud.filter((c) => c.cells > 3e7).map((c) => c.cells * c.cloud.steps / c.cloud.stepping_s / 1e9);
const oursBig = withCloud.filter((c) => c.cells > 3e7).map((c) => c.gcells_per_s);
append("cap-ratio", t("sc.cl.ratio", {
  sm: rng(fmt(Math.min(...small)), fmt(Math.max(...small))), lg: rng(fmt(Math.min(...large)), fmt(Math.max(...large))),
  clo: fmt(Math.min(...cloudBig), 0), chi: fmt(Math.max(...cloudBig), 0), olo: fmt(Math.min(...oursBig), 0), ohi: fmt(Math.max(...oursBig), 0) }));
const sameSteps = withCloud.filter((c) => c.steps === c.cloud.steps).length;
const diffs = (pred) => withCloud.filter(pred).map((c) => c.cloud.rel_diff);
const wgMax = Math.max(...diffs((c) => c.scene === "waveguide"));
const slab1Max = Math.max(...diffs((c) => c.scene === "slab" && sp(c) === 1));
const sphereDiffs = grid("sphere", 1).map((c) => sci(c.cloud.rel_diff)).join(", ");
const sphRef = grid("sphere", 1).at(-1).reference;
append("cap-cloud", t("sc.cl.cap1b"));

// ---- the staircasing note
{
  const pr = D.staircase_probe, s6 = C.find((c) => c.name === "slab_s6");
  document.getElementById("note-extras").innerHTML = `<b>${t("sc.ex.h")}</b> ` + t("sc.ex.text", {
    pt: fmt(pr.openem_point_sampling, 4), as: fmt(pr.openem_cloud_assignment, 4), cl: fmt(pr.cloud, 4), ref: fmt(pr.analytic, 4),
    n12: pr.ex_samples_point_sampling, n13: pr.ex_samples_cloud_assignment, s6: fmt(s6.value, 4) });
}

// ---- the three answers
{
  const r = { slab: lastHalving("slab"), sphere: lastHalving("sphere"), waveguide: lastHalving("waveguide") };
  const works = Object.values(r).map((x) => x.cells * x.steps), times = Object.values(r).map((x) => x.time);
  const thr = C.filter((c) => c.cells > 3e7).map((c) => c.gcells_per_s);
  const wgd = dom("waveguide"), sld = dom("slab"), spd = dom("sphere");
  document.getElementById("ans1").innerHTML = t("sc.ans1", {
    lo: fmt(Math.min(...thr), 0), hi: fmt(Math.max(...thr), 0), wg0: wgd[0].steps, wg1: wgd.at(-1).steps,
    sl0: sld[0].steps, sl1: sld.at(-1).steps, slx: sld.at(-1).size, sp0: spd[0].steps, sp1: spd.at(-1).steps, spx: spd.at(-1).size,
    inv: sci(Math.max(inv.slab.ours, inv.sphere.ours, inv.waveguide.ours)),
    b: Math.round(memSlope), n: Math.round(80e9 / memSlope / 1e6), nyi: (80e9 / memSlope / 1e8).toFixed(1) });
  document.getElementById("ans2").innerHTML = t("sc.ans2", {
    work: rng(fmt(Math.min(...works), 0), fmt(Math.max(...works), 0)), time: rng(fmt(Math.min(...times), 0), fmt(Math.max(...times), 0)),
    s1: conv.slab_sp1.order.map((x) => fmt(x)).join(", "), p1: conv.sphere_sp1.self_order.map((x) => fmt(x)).join(", "),
    ws: conv.waveguide_sp1.self_order.map((x) => fmt(x)).join(", "),
    wl: fmt(conv.waveguide_sp1.limit_rel * 100, 4), wc: fmt(conv.waveguide_sp1.cloud_limit_rel * 100, 4),
    s0: conv.slab_sp0.order.map((x) => fmt(x)).join(", "),
    oo: pct((grid("sphere", 1).at(-1).value / sphRef - 1) * 100), co: pct((grid("sphere", 1).at(-1).cloud.value / sphRef - 1) * 100) });
  document.getElementById("ans3").innerHTML = t("sc.ans3", {
    n: withCloud.length, wg: sci(wgMax), slab: sci(slab1Max), sph: sphereDiffs, same: sameSteps,
    sm: rng(fmt(Math.min(...small)), fmt(Math.max(...small))), lg: rng(fmt(Math.min(...large)), fmt(Math.max(...large))),
    credit: fmt(D.cloud_credit_total, 2) });
}

// ---- every run
const ta = document.querySelector("#t-all tbody");
for (const c of C) {
  const k = c.cloud || {};
  ta.insertAdjacentHTML("beforeend", `<tr><td>${c.name}</td><td>${c.cells.toLocaleString()}</td><td>${c.steps}${k.steps && k.steps !== c.steps ? " / " + k.steps : ""}</td>
    <td>${fmt(c.stepping_s, 3)}</td><td>${fmt(k.stepping_s, 3)}</td><td>${c.peak_mem_mb ?? "-"}</td><td>${fmt(c.value, 6)}</td><td>${fmt(k.value, 6)}</td>
    <td>${sci(c.rel_err)}</td><td>${sci(k.rel_diff)}</td><td>${fmt(k.credit, 3)}</td></tr>`);
}
