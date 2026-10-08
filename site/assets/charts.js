// SPDX-License-Identifier: GPL-3.0-or-later
// Minimal SVG charts: log axes, scatter, stacked bars, lines. Colours come from CSS variables so
// that every chart follows the light and dark theme.
const NS = "http://www.w3.org/2000/svg";

export function el(tag, attrs = {}, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

export function logScale(lo, hi, a, b) {
  const l0 = Math.log10(lo), l1 = Math.log10(hi);
  return (v) => a + ((Math.log10(v) - l0) / (l1 - l0)) * (b - a);
}

export function linScale(lo, hi, a, b) { return (v) => a + ((v - lo) / (hi - lo)) * (b - a); }

export function sup(k) {
  const map = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴",
                5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  return "10" + String(k).split("").map((c) => map[c] ?? c).join("");
}

/** Decade range that contains every value. */
export function decades(values) {
  const v = values.filter((x) => x > 0);
  return [10 ** Math.floor(Math.log10(Math.min(...v))), 10 ** Math.ceil(Math.log10(Math.max(...v)))];
}

/**
 * Log-log (or log-x) frame. Returns {svg, X, Y, plot} where plot is the group to draw into.
 * opts: width, height, margin {l,r,t,b}, x: [lo, hi], y: [lo, hi], ylog (default true),
 * xlabel, ylabel, xtick(v) / ytick(v) formatters, xticks / yticks (default: one per decade on a log axis).
 */
export function frame(opts) {
  const W = opts.width ?? 760, H = opts.height ?? 420;
  const m = Object.assign({ l: 64, r: 24, t: 16, b: 50 }, opts.margin || {});
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  const xlog = opts.xlog !== false;
  const X = xlog ? logScale(opts.x[0], opts.x[1], m.l, W - m.r) : linScale(opts.x[0], opts.x[1], m.l, W - m.r);
  const ylog = opts.ylog !== false;
  const Y = ylog ? logScale(opts.y[0], opts.y[1], H - m.b, m.t) : linScale(opts.y[0], opts.y[1], H - m.b, m.t);
  const grid = el("g");
  const tickX = opts.xtick || ((v) => (xlog ? sup(Math.round(Math.log10(v))) : String(v)));
  const xt = opts.xticks
    || (xlog ? Array.from({ length: Math.round(Math.log10(opts.x[1]) - Math.log10(opts.x[0])) + 1 }, (_, i) => opts.x[0] * 10 ** i) : []);
  for (const v of xt) {
    const x = X(v);
    grid.append(el("line", { x1: x, x2: x, y1: m.t, y2: H - m.b, style: "stroke:var(--grid)" }));
    grid.append(el("text", { x, y: H - m.b + 18, "text-anchor": "middle", "font-size": 12, style: "fill:var(--muted)" }, tickX(v)));
  }
  const yt = opts.yticks
    || (ylog ? Array.from({ length: Math.round(Math.log10(opts.y[1]) - Math.log10(opts.y[0])) + 1 }, (_, i) => opts.y[0] * 10 ** i) : []);
  const tickY = opts.ytick || ((v) => (ylog ? sup(Math.round(Math.log10(v))) : String(v)));
  for (const v of yt) {
    const y = Y(v);
    grid.append(el("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, style: "stroke:var(--grid)" }));
    grid.append(el("text", { x: m.l - 8, y: y + 4, "text-anchor": "end", "font-size": 12, style: "fill:var(--muted)" }, tickY(v)));
  }
  svg.append(grid);
  if (opts.xlabel) svg.append(el("text", { x: (m.l + W - m.r) / 2, y: H - 10, "text-anchor": "middle", "font-size": 13, style: "fill:var(--ink-2)" }, opts.xlabel));
  if (opts.ylabel) svg.append(el("text", { x: 14, y: (m.t + H - m.b) / 2, "text-anchor": "middle", "font-size": 13, transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})`, style: "fill:var(--ink-2)" }, opts.ylabel));
  const plot = el("g");
  svg.append(plot);
  return { svg, X, Y, plot, W, H, m };
}

export function dot(plot, x, y, r, colorVar, title) {
  const c = el("circle", { cx: x, cy: y, r, style: `fill:var(${colorVar});stroke:var(--surface);stroke-width:1.5;fill-opacity:0.85` });
  if (title) c.append(el("title", {}, title));
  plot.append(c);
  return c;
}

export function ring(plot, x, y, r, colorVar, title) {
  const c = el("circle", { cx: x, cy: y, r, style: `fill:var(--surface);stroke:var(${colorVar});stroke-width:2` });
  if (title) c.append(el("title", {}, title));
  plot.append(c);
  return c;
}

export function hline(f, y, label, colorVar = "--ink-2", align = "end") {
  f.plot.append(el("line", { x1: f.m.l, x2: f.W - f.m.r, y1: y, y2: y, style: `stroke:var(${colorVar})`, "stroke-width": 1.2 }));
  if (!label) return;
  const x = align === "start" ? f.m.l + 6 : f.W - f.m.r - 4;
  f.plot.append(el("text", { x, y: y - 5, "text-anchor": align, "font-size": 12, style: `fill:var(${colorVar === "--axis" ? "--muted" : colorVar})` }, label));
}

export function polyline(f, pts, colorVar, dashed = false) {
  f.plot.append(el("polyline", {
    points: pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" "), fill: "none",
    style: `stroke:var(${colorVar})`, "stroke-width": 2, "stroke-linejoin": "round",
    ...(dashed ? { "stroke-dasharray": "5 4" } : {}),
  }));
}

/** Horizontal stacked bars. rows: [{label, parts: [{value, colorVar, name}]}]. */
export function stackedBars(rows, opts = {}) {
  const W = opts.width ?? 760, L = opts.labelWidth ?? 170, R = 30, bh = 22, gap = 16;
  const H = rows.length * (bh + gap) + 8;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  const max = Math.max(...rows.map((r) => r.parts.reduce((a, p) => a + p.value, 0)));
  rows.forEach((r, i) => {
    const y = 4 + i * (bh + gap);
    svg.append(el("text", { x: L - 10, y: y + bh / 2 + 5, "text-anchor": "end", "font-size": 13, style: "fill:var(--ink)" }, r.label));
    let x = L;
    for (const p of r.parts) {
      if (!p.value) continue;
      const w = (p.value / max) * (W - L - R) - 2;
      const rect = el("rect", { x, y, width: Math.max(w, 1), height: bh, rx: 3, style: `fill:var(${p.colorVar})` });
      rect.append(el("title", {}, `${r.label}: ${p.name} ${p.value}`));
      svg.append(rect);
      if (w > 28) svg.append(el("text", { x: x + w / 2, y: y + bh / 2 + 5, "text-anchor": "middle", "font-size": 12, "font-weight": 600, style: "fill:#fff" }, String(p.value)));
      x += w + 2;
    }
  });
  return svg;
}

export function legend(items) {
  const div = document.createElement("div");
  div.className = "legend";
  for (const [label, colorVar, round] of items) {
    const s = document.createElement("span");
    const i = document.createElement("i");
    i.style.background = `var(${colorVar})`;
    if (round) i.style.borderRadius = "50%";
    s.append(i, document.createTextNode(label));
    div.append(s);
  }
  return div;
}

export function median(a) {
  const s = [...a].sort((x, y) => x - y), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}
