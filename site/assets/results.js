// SPDX-License-Identifier: GPL-3.0-or-later
import { frame, dot, hline, legend, stackedBars, decades, median } from "./charts.js";

await OE.ready;
const t = OE.t;
const [rows, perf] = await Promise.all([OE.load("data/comparisons.json"), OE.load("data/performance.json")]);
const VERDICTS = [["agree", "--v-agree", "agree"], ["close", "--v-close", "close"], ["trajectory divergence", "--v-traj", "traj"]];
const CATS = ["Tutorial", "Example Library", "Inverse Design"];
const CATVAR = { Tutorial: "--s1", "Example Library": "--s2", "Inverse Design": "--s3" };
const vName = (v) => t("verdict." + v);
const cName = (c) => t("cat." + c);
const esc = (v) => String(v ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pct = (x) => (x === null || x === undefined ? "-" : (x * 100).toFixed(x < 0.01 ? 2 : 1) + " %");

// --- tiles
const count = (v) => rows.filter((r) => r.verdict === v).length;
const nums = rows.reduce((a, r) => a + (r.numbers || 0), 0);
const figs = rows.reduce((a, r) => a + (r.figures || 0), 0);
document.getElementById("tiles").innerHTML = [
  [rows.length, t("res.tile.nb")], [count("agree"), vName("agree")], [count("close"), vName("close")],
  [count("trajectory divergence"), vName("trajectory divergence")],
  [nums.toLocaleString(), t("res.tile.nums")], [figs.toLocaleString(), t("res.tile.figs")],
].map(([v, l]) => `<div class="card stat"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

// --- verdict bars per category
document.getElementById("verdict-legend").append(legend(VERDICTS.map(([v, c]) => [vName(v), c])));
const barRows = CATS.map((c) => ({ label: `${cName(c)} (${rows.filter((r) => r.category === c).length})`,
  parts: VERDICTS.map(([v, col]) => ({ name: vName(v), colorVar: col, value: rows.filter((r) => r.category === c && r.verdict === v).length })) }));
barRows.push({ label: `${t("res.total")} (${rows.length})`, parts: VERDICTS.map(([v, col]) => ({ name: vName(v), colorVar: col, value: count(v) })) });
document.getElementById("verdict-chart").append(stackedBars(barRows));

// --- speed scatter
const xs = perf.map((p) => p.work), ys = perf.map((p) => p.stepping_ratio);
const f = frame({ x: decades(xs), y: [0.01, 100], xlabel: t("res.speed.x"), ylabel: t("res.speed.y"),
  ytick: (v) => String(v) });
hline(f, f.Y(1), t("res.speed.same"), "--axis", "start");
const med = median(ys);
hline(f, f.Y(med), t("res.speed.median", { v: med.toFixed(2) }));
for (const p of perf) {
  dot(f.plot, f.X(p.work), f.Y(Math.max(p.stepping_ratio, 0.011)), 5, CATVAR[p.category],
    `${p.sim} (${cName(p.category)})\n${t("res.speed.tip", { r: p.stepping_ratio.toFixed(2), w: p.work.toExponential(2) })}`);
}
document.getElementById("speed-legend").append(legend(CATS.map((c) => [`${cName(c)} (${perf.filter((p) => p.category === c).length})`, CATVAR[c], true])));
document.getElementById("speed-chart").append(f.svg);
const faster = ys.filter((y) => y < 1).length;
document.getElementById("speed-cap").insertAdjacentHTML("beforeend",
  " " + t("res.speed.summary", { n: perf.length, f: faster, m: med.toFixed(2) }));

// --- table
const fc = document.getElementById("f-cat"), fv = document.getElementById("f-ver");
for (const c of CATS) fc.append(new Option(cName(c), c));
for (const [v] of VERDICTS) fv.append(new Option(vName(v), v));
const tbody = document.querySelector("#nb-table tbody");
function render() {
  const q = document.getElementById("q").value.trim().toLowerCase();
  const shown = rows.filter((r) => (!fc.value || r.category === fc.value) && (!fv.value || r.verdict === fv.value)
    && (!q || r.notebook.toLowerCase().includes(q)));
  tbody.innerHTML = "";
  for (const r of shown) {
    const tr = document.createElement("tr");
    const chip = VERDICTS.find(([v]) => v === r.verdict)?.[2] ?? "";
    tr.innerHTML = `<td><a href="${esc(r.url)}" rel="noopener">${esc(r.notebook)}</a></td><td>${cName(r.category)}</td>
      <td><span class="chip ${chip}">${vName(r.verdict)}</span></td><td class="num">${r.numbers}</td>
      <td class="num">${pct(r.max_rel_diff)}</td><td class="num">${r.figures}</td><td class="num">${pct(r.max_pixel_diff)}</td>`;
    tr.addEventListener("click", (ev) => { if (ev.target.tagName !== "A") openDetail(r); });
    tbody.append(tr);
  }
  document.getElementById("count").textContent = t("res.count", { n: shown.length, total: rows.length });
}
for (const id of ["q", "f-cat", "f-ver"]) document.getElementById(id).addEventListener("input", render);
render();

// --- detail drawer
const detail = document.getElementById("detail");
async function openDetail(r) {
  detail.classList.remove("hide");
  detail.innerHTML = `<button class="btn close" type="button">${t("res.close")}</button><h2 style="margin-top:0">${esc(r.notebook)}</h2><p class="muted">${t("res.loading")}</p>`;
  detail.querySelector(".close").addEventListener("click", () => detail.classList.add("hide"));
  const d = await OE.load(`data/comparisons/${r.notebook}.json`);
  const numbers = [...(d.numbers || [])].sort((a, b) => (b.rel_diff ?? 0) - (a.rel_diff ?? 0));
  const numRows = numbers.slice(0, 200).map((n) => `<tr><td class="num">${esc(n.cell)}</td>
      <td class="small" style="max-width:220px;overflow-wrap:anywhere">${esc(n.label)}</td><td>${esc(n.reference)}</td>
      <td>${esc(n.openem)}</td><td class="num">${pct(n.rel_diff)}</td></tr>`).join("");
  const figRows = (d.figures || []).map((g) => `<tr><td class="num">${g.cell}</td><td class="num">${g.index}</td><td class="num">${pct(g.pixel_diff)}</td></tr>`).join("");
  detail.innerHTML = `<button class="btn close" type="button">${t("res.close")}</button>
    <h2 style="margin-top:0">${esc(r.notebook)}</h2>
    <p>${esc(cName(r.category))} · <span class="chip">${esc(vName(r.verdict))}</span> · ${esc(t("res.refsrc"))}: ${esc(t("src." + d.reference_source))}</p>
    <p><a href="${r.url}" rel="noopener">${t("res.original")}</a> ·
      <a href="${OE.REPO}/blob/main/docs/comparisons/${r.notebook}.md" rel="noopener">${t("res.fullpage")}</a></p>
    <h3>${t("res.numbers", { n: numbers.length })}</h3>
    ${numbers.length ? `<div class="tablewrap"><table><thead><tr><th>${t("res.cell")}</th><th>${t("res.line")}</th><th>${t("res.ref")}</th><th>OpenEM</th><th class="num">${t("res.diff")}</th></tr></thead><tbody>${numRows}</tbody></table></div>`
      : `<p class="muted">${t("res.nonumbers")}</p>`}
    ${numbers.length > 200 ? `<p class="small muted">${t("res.first200")}</p>` : ""}
    <h3>${t("res.figures", { n: (d.figures || []).length })}</h3>
    <div class="tablewrap"><table><thead><tr><th>${t("res.cell")}</th><th>${t("res.fig")}</th><th class="num">${t("res.pix")}</th></tr></thead><tbody>${figRows}</tbody></table></div>`;
  detail.querySelector(".close").addEventListener("click", () => detail.classList.add("hide"));
}
document.addEventListener("keydown", (e) => { if (e.key === "Escape") detail.classList.add("hide"); });
