// SPDX-License-Identifier: GPL-3.0-or-later
// The chat page of openem serve: a chat that writes the simulation description, a viewer for the
// model and its mesh, a run button, and the results with a second chat about them. Everything it
// shows comes from the local server (/api/studio, /api/projects/...); see openem/ui/api.py.
import { el, frame, polyline, legend } from "./charts.js";
import { View3D } from "./view3d.js";
import { Pattern3D } from "./pattern3d.js";
import { FieldMap } from "./fieldmap.js";

await OE.ready;
const t = OE.t;
const $ = (id) => document.getElementById(id);
const AX = "xyz";

async function api(method, path, body) {
  const r = await fetch(path, { method, headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined });
  let j = {};
  try { j = await r.json(); } catch (e) { /* no JSON in the answer */ }
  if (!r.ok) throw Object.assign(new Error(j.error || `HTTP ${r.status}`), { model: !!j.model });
  return j;
}

/** The words for a message that was not answered. A failure of the language model is said to be
 *  one: it says nothing about the simulation or the solver. */
const unanswered = (error, model) => t(model ? "c.chat.model" : "c.chat.failed", { error });

const num = (v, digits = 4) => (Number.isFinite(v) ? String(Number(v.toPrecision(digits))) : "-");
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
function freqUnit(fmax) {
  for (const [scale, name] of [[1e12, "THz"], [1e9, "GHz"], [1e6, "MHz"], [1e3, "kHz"]]) if (fmax >= scale) return { scale, name };
  return { scale: 1, name: "Hz" };
}
const hertz = (f) => { const u = freqUnit(f); return `${num(f / u.scale, 3)} ${u.name}`; };
function node(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v; else e.setAttribute(k, v);
  }
  e.append(...children);
  return e;
}

// ---------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------
const S = { model: null, info: {}, project: null, state: null, chat: "setup", work: "mesh", run: null, runData: null,
            busy: false, poll: 0, token: 0, chatPoll: 0, chatMisses: 0 };

let local = false;
try { local = !!(await (await fetch("api/health")).json()).studio; } catch (e) { /* a static copy of the site */ }
$("off").classList.toggle("hide", local);
$("app").classList.toggle("hide", !local);

// ---------------------------------------------------------------------------------------------
// Text of the assistant: paragraphs, lists, bold and code, built as nodes (never as markup)
// ---------------------------------------------------------------------------------------------
function inline(text) {
  const out = [];
  for (const part of text.split(/(\*\*[^*]+\*\*|`[^`]+`)/)) {
    if (!part) continue;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) out.push(node("b", { text: part.slice(2, -2) }));
    else if (part.startsWith("`") && part.endsWith("`") && part.length > 2) out.push(node("code", { text: part.slice(1, -1) }));
    else out.push(document.createTextNode(part));
  }
  return out;
}

/** A table written with bars: the first row is the head when a row of dashes follows it. */
function table(rows) {
  const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  const rule = (row) => cells(row).every((c) => /^:?-{2,}:?$/.test(c));
  const head = rows.length > 1 && rule(rows[1]) ? cells(rows[0]) : null;
  const body = rows.filter((row, k) => !rule(row) && !(head && k === 0)).map(cells);
  const tr = (row, tag) => node("tr", {}, ...row.map((c) => node(tag, {}, ...inline(c))));
  const out = node("table", {});
  if (head) out.append(node("thead", {}, tr(head, "th")));
  out.append(node("tbody", {}, ...body.map((row) => tr(row, "td"))));
  return node("div", { class: "tablewrap" }, out);
}

function rich(text) {
  const frag = document.createDocumentFragment();
  const lines = text.replace(/\r/g, "").split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    if (line.trim().startsWith("```")) {
      const code = [];
      for (i++; i < lines.length && !lines[i].trim().startsWith("```"); i++) code.push(lines[i]);
      i++;
      frag.append(node("pre", {}, node("code", { text: code.join("\n") })));
    } else if (/^\s*\|/.test(line)) {
      const rows = [];
      for (; i < lines.length && /^\s*\|/.test(lines[i]); i++) rows.push(lines[i]);
      frag.append(table(rows));
    } else if (/^\s*([-*•]|\d+[.)])\s+/.test(line)) {
      const ordered = /^\s*\d+[.)]\s+/.test(line), list = node(ordered ? "ol" : "ul");
      for (; i < lines.length && /^\s*([-*•]|\d+[.)])\s+/.test(lines[i]); i++) {
        list.append(node("li", {}, ...inline(lines[i].replace(/^\s*([-*•]|\d+[.)])\s+/, ""))));
      }
      frag.append(list);
    } else {
      const para = [];
      for (; i < lines.length && lines[i].trim() && !/^\s*([-*•]|\d+[.)])\s+/.test(lines[i])
             && !/^\s*\|/.test(lines[i]) && !lines[i].trim().startsWith("```"); i++) para.push(lines[i].replace(/^#+\s*/, ""));
      const p = node("p");
      para.forEach((ln, k) => { if (k) p.append(node("br")); p.append(...inline(ln)); });
      frag.append(p);
    }
  }
  return frag;
}

// ---------------------------------------------------------------------------------------------
// The chat
// ---------------------------------------------------------------------------------------------
const TOOL_TEXT = { set_simulation: "c.tool.set", design_patch_antenna: "c.tool.patch", get_simulation: "c.tool.get",
                    get_overview: "c.tool.overview", get_curve: "c.tool.curve", find_in_curve: "c.tool.find",
                    get_pattern: "c.tool.pattern", get_flux: "c.tool.flux", get_orders: "c.tool.orders", get_run_results: "c.tool.run",
                    show_plot: "c.tool.plot" };

function chatMessages() {
  if (S.chat === "setup") return S.state ? S.state.chat : [];
  return S.runData ? S.runData.chat || [] : [];
}

/** What the server says about the shown chat besides its messages: `pending` is the message being
 *  answered ({text, steps, seconds}), `chat_error` the last one that could not be answered. */
function chatSide() {
  const src = S.chat === "setup" ? S.state : S.runData;
  return { pending: (src && src.pending) || null, failed: (src && src.chat_error) || null };
}

function toolLine(m) {
  const text = m.ok ? t(TOOL_TEXT[m.name] || "c.tool.other", { name: m.name })
    : m.text ? t("c.tool.failed", { name: m.name, error: m.text }) : m.name;
  return node("div", { class: "msg tool" + (m.ok ? "" : " bad"), text: (m.ok ? "✓ " : "✗ ") + text });
}

/** A chart the assistant asked for: curves [{quantity, port, other_port, run, frequency_hz, values}]. */
function plotFigure(p) {
  const colors = ["--s1", "--s2", "--s3", "--s4"];
  const fu = freqUnit(Math.max(...p.curves.flatMap((c) => c.frequency_hz)));
  const runs = new Set(p.curves.map((c) => c.run)).size > 1;
  const kinds = new Set(p.curves.map((c) => c.quantity)).size > 1;
  const name = (c) => {
    const s = `S(${c.other_port || c.port}, ${c.port})`;
    const what = c.quantity === "s_db" ? s : c.quantity === "s_phase_deg" ? `${s} ${t("c.plot.phase")}`
      : `${t("c.plot." + c.quantity)} ${c.port}`;
    return runs ? `${what} · ${c.run}` : what;
  };
  const axis = kinds ? "" : t("c.plot.axis." + p.curves[0].quantity);
  const drawn = chart(p.curves.map((c, i) => ({ x: c.frequency_hz.map((f) => f / fu.scale), y: c.values, color: colors[i % 4], name: name(c),
    ...(c.quantity === "s_phase_deg" ? { wrap: 360 } : {}) })), t("c.res.freq", { unit: fu.name }), axis, undefined, { x: fu.name });
  const fig = figure(p.title || t("c.plot.title"), drawn.svg, legend(p.curves.map((c, i) => [name(c), colors[i % 4]])));
  fig.classList.add("chatplot");
  return fig;
}

function renderChat(waiting) {
  const log = $("chat-log");
  log.replaceChildren();
  const msgs = chatMessages();
  const { pending, failed } = chatSide();
  const asked = waiting ? { text: waiting, steps: [], seconds: 0 } : pending;
  const resultsReady = S.runData && S.runData.status.state === "done";
  if (!msgs.length && !asked && !failed) {
    const key = S.chat === "setup" ? (S.model ? "c.chat.empty.setup" : "c.chat.empty.nomodel")
      : (resultsReady ? "c.chat.empty.results" : "c.chat.empty.norun");
    log.append(node("div", { class: "empty", text: t(key) }));
  }
  for (const m of msgs) {
    if (m.role === "tool") {
      log.append(toolLine(m));
      if (m.plot) log.append(plotFigure(m.plot));
    } else {
      const div = node("div", { class: "msg " + m.role });
      if (m.role === "assistant") div.append(rich(m.text)); else div.textContent = m.text;
      log.append(div);
    }
  }
  if (asked) {
    log.append(node("div", { class: "msg user", text: asked.text }));
    for (const step of asked.steps) log.append(toolLine({ name: step.name, ok: step.ok, text: "" }));
    const time = asked.seconds >= 5 ? ` ${Math.round(asked.seconds)} s` : "";
    log.append(node("div", { class: "msg wait", text: t("c.chat.wait") + time }));
  } else if (failed) {
    log.append(node("div", { class: "msg user", text: failed.text }));
    log.append(node("div", { class: "msg tool bad", text: "✗ " + unanswered(failed.error, failed.model) }));
  }
  log.scrollTop = log.scrollHeight;
  const last = log.lastElementChild;             // an answer longer than the log is read from its beginning
  if (last && last.classList.contains("assistant") && last.offsetHeight > log.clientHeight) log.scrollTop = last.offsetTop - log.offsetTop;

  const usable = !!S.model && (S.chat === "setup" || resultsReady);
  $("chat-input").disabled = !usable || S.busy || !!pending;
  $("send").disabled = !usable || S.busy || !!pending;
  const starters = $("starters");
  starters.replaceChildren();
  if (usable && !msgs.length && !asked && !failed) {
    // questions that fit what was simulated: a one-port, a structure between ports, or none
    const nports = S.chat === "setup" ? 0 : ((S.runData.results || {}).ports || []).length;
    const keys = S.chat === "setup" ? ["c.start.patch", "c.start.sphere"]
      : nports === 1 ? ["c.start.res", "c.start.band", "c.start.z"]
      : nports > 1 ? ["c.start.pass", "c.start.match", "c.start.cut"] : ["c.start.power", "c.start.field"];
    for (const k of keys) {
      const b = node("button", { class: "btn", type: "button", text: t(k) });
      b.addEventListener("click", () => { $("chat-input").value = t(k); $("chat-input").focus(); });
      starters.append(b);
    }
  }
  document.querySelectorAll("#chat-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.c === S.chat));
  $("chat-input").placeholder = t(S.chat === "setup" ? "c.chat.placeholder" : "c.chat.placeholder.results");
}

/** Send a message. The server answers at once when the model is quick; otherwise it reports the
 *  message as pending, and followChat reads the chat again until the answer is there. */
async function send(text) {
  if (S.busy || chatSide().pending || !text.trim()) return;
  S.busy = true;
  $("chat-note").textContent = "";
  $("chat-note").classList.remove("bad");
  renderChat(text.trim());
  const project = S.project, run = S.run;
  try {
    if (S.chat === "setup") {
      const before = S.state.chat.length;
      const state = await api("POST", `api/projects/${project}/chat`, { message: text });
      if (S.project === project) {
        S.state = state;
        $("chat-input").value = "";
        renderProjects();
        renderWork(true);
        settle(state, before, text);
      }
    } else {
      const before = S.runData.chat.length;
      const out = await api("POST", `api/projects/${project}/runs/${run}/chat`, { message: text });
      if (S.project === project && S.run === run) {
        Object.assign(S.runData, out);
        $("chat-input").value = "";
        settle(S.runData, before, text);
      }
    }
  } catch (e) {
    $("chat-note").textContent = e.model ? unanswered(e.message, true) : e.message;
    $("chat-note").classList.add("bad");
  }
  S.busy = false;
  renderChat();
  followChat();
}

/** A message that got no answer goes back into the input box, unless something was typed since.
 *  `before` is the number of messages the chat had while the message was being answered: when it
 *  has not grown and no error is reported, the server lost the message (it was restarted). */
function settle(src, before, asked) {
  if (src.pending) return;
  const lost = !src.chat_error && src.chat.length === before;
  const text = src.chat_error ? src.chat_error.text : lost ? asked : "";
  if (text && !$("chat-input").value) $("chat-input").value = text;
  if (lost) {
    $("chat-note").textContent = t("c.chat.lost");
    $("chat-note").classList.add("bad");
  }
}

/** While a message of the setup chat or of the shown run is being answered, read that chat again
 *  every second and a half. The mesh is drawn again when a tool has changed the description. */
function followChat() {
  clearTimeout(S.chatPoll);
  const project = S.project, run = S.run;
  const setup = !!(S.state && S.state.pending), results = !!(S.runData && S.runData.pending);
  if (!setup && !results) { S.chatMisses = 0; return; }
  S.chatPoll = setTimeout(async () => {
    try {
      if (setup) {
        const state = await api("GET", `api/projects/${project}`);
        if (S.project !== project) return;
        const changed = JSON.stringify(state.description) !== JSON.stringify(S.state.description);
        const before = S.state.chat.length, asked = S.state.pending ? S.state.pending.text : "";
        S.state = state;
        if (changed || !state.pending) { renderProjects(); renderWork(changed); }
        settle(state, before, asked);
      }
      if (results) {
        const data = await api("GET", `api/projects/${project}/runs/${run}`);
        if (S.project !== project || S.run !== run) return;
        const before = S.runData.chat.length, asked = S.runData.pending ? S.runData.pending.text : "";
        Object.assign(S.runData, { chat: data.chat, pending: data.pending, chat_error: data.chat_error });
        settle(S.runData, before, asked);
      }
      S.chatMisses = 0;
    } catch (e) {
      if (++S.chatMisses >= 5) {                 // the server is gone: stop asking, and say so
        if (S.state) S.state.pending = null;
        if (S.runData) S.runData.pending = null;
        $("chat-note").textContent = e.message;
        $("chat-note").classList.add("bad");
      }
    }
    renderChat();
    followChat();
  }, 1500);
}

$("chat-form").addEventListener("submit", (e) => { e.preventDefault(); send($("chat-input").value); });
$("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send($("chat-input").value); }
});
document.querySelectorAll("#chat-tabs button").forEach((b) => b.addEventListener("click", () => { S.chat = b.dataset.c; renderChat(); }));

// ---------------------------------------------------------------------------------------------
// The viewer: a cut through the model with the grid lines over it
// ---------------------------------------------------------------------------------------------
const DIELECTRIC = ["--s1", "--s3", "--s4", "#8b5cf6", "#0ea5b7", "#c2410c"];
const ELEMENT = "#d6409f";                  // a lumped resistor, inductor or capacitor

/** What a box-like thing (object, port, monitor) leaves on the cut: [] when the cut misses it. */
function cutBox(lo, hi, a, b, n, pos, tol) {
  if (pos < lo[n] - tol || pos > hi[n] + tol) return [];
  const thinA = hi[a] - lo[a] <= tol, thinB = hi[b] - lo[b] <= tol;
  if (thinA && thinB) return [{ kind: "dot", u: lo[a], v: lo[b] }];
  if (thinA || thinB) return [{ kind: "line", u0: lo[a], v0: lo[b], u1: hi[a], v1: hi[b] }];
  return [{ kind: "rect", u0: lo[a], u1: hi[a], v0: lo[b], v1: hi[b], flat: hi[n] - lo[n] <= tol }];
}

/** Where a closed surface of triangles crosses the cut: closed outlines. */
function cutSurface(o, a, b, n, pos) {
  const section = (above) => {
    const at = new Map(), links = new Map();         // of every crossed edge: the point, and the edges next to it
    for (const face of o.faces) {
      const ends = [];
      for (let i = 0; i < 3; i++) {
        const p = Math.min(face[i], face[(i + 1) % 3]), q = Math.max(face[i], face[(i + 1) % 3]);
        const P = o.vertices[p], Q = o.vertices[q], key = `${p} ${q}`, f = (pos - P[n]) / (Q[n] - P[n]);
        if (above(P[n]) === above(Q[n])) continue;
        if (!at.has(key)) { at.set(key, [P[a] + f * (Q[a] - P[a]), P[b] + f * (Q[b] - P[b])]); links.set(key, []); }
        ends.push(key);
      }
      if (ends.length) { links.get(ends[0]).push(ends[1]); links.get(ends[1]).push(ends[0]); }
    }
    const loops = [], seen = new Set();
    for (const first of at.keys()) {
      const loop = [];
      for (let key = first; key !== undefined && !seen.has(key); key = links.get(key).find((k) => !seen.has(k))) {
        seen.add(key); loop.push(at.get(key));
      }
      if (loop.length > 2) loops.push(loop);
    }
    return loops;
  };
  const loops = section((x) => x > pos);
  return loops.length ? loops : section((x) => x >= pos);       // the cut touches the highest point
}

function cutObject(o, a, b, n, pos, tol) {
  if (o.shape === "box") return cutBox(o.lo, o.hi, a, b, n, pos, tol);
  if (o.shape === "sphere") {
    const d = pos - o.center[n];
    return Math.abs(d) < o.radius ? [{ kind: "circle", u: o.center[a], v: o.center[b], r: Math.sqrt(o.radius ** 2 - d * d) }] : [];
  }
  const w = AX.indexOf(o.axis);
  if (o.shape === "cylinder") {
    const half = o.length / 2, c = o.center;
    if (n === w) return Math.abs(pos - c[w]) <= half + tol ? [{ kind: "circle", u: c[a], v: c[b], r: o.radius }] : [];
    const d = pos - c[n];
    if (Math.abs(d) >= o.radius) return [];
    const hw = Math.sqrt(o.radius ** 2 - d * d);
    return a === w ? [{ kind: "rect", u0: c[w] - half, u1: c[w] + half, v0: c[b] - hw, v1: c[b] + hw }]
      : [{ kind: "rect", u0: c[a] - hw, u1: c[a] + hw, v0: c[w] - half, v1: c[w] + half }];
  }
  if (o.shape === "mesh") {
    const loops = cutSurface(o, a, b, n, pos);
    return loops.length ? [{ kind: "poly", loops }] : [];
  }
  // polygon: its corners lie in the plane of the two axes other than w, in the order of x, y, z
  const [r0, r1] = o.range, loops = [o.vertices, ...(o.holes || [])];
  if (n === w) return pos >= r0 - tol && pos <= r1 + tol ? [{ kind: "poly", loops, flat: r1 - r0 <= tol }] : [];
  const [p] = [0, 1, 2].filter((d) => d !== w);
  const along = n === p ? 0 : 1, other = 1 - along, hits = [];
  for (const loop of loops) loop.forEach((A, i) => {
    const B = loop[(i + 1) % loop.length];
    if ((A[along] > pos) !== (B[along] > pos)) hits.push(A[other] + ((pos - A[along]) / (B[along] - A[along])) * (B[other] - A[other]));
  });
  hits.sort((x, y) => x - y);
  const out = [], thin = r1 - r0 <= tol;
  for (let i = 0; i + 1 < hits.length; i += 2) {
    const [u0, u1, v0, v1] = a === w ? [r0, r1, hits[i], hits[i + 1]] : [hits[i], hits[i + 1], r0, r1];
    out.push({ kind: thin ? "line" : "rect", u0, u1, v0, v1 });
  }
  return out;
}

function niceStep(raw) {
  const p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}

class Viewer {
  constructor(canvas, hover, onPlainScroll = () => {}) {
    this.cv = canvas; this.hover = hover; this.onPlainScroll = onPlainScroll;
    this.pv = null; this.plane = "xy"; this.pos = 0; this.grid = true;
    this.view = null; this.drag = null; this.colors = new Map();
    // A plain scroll moves the page, as everywhere else on it; with Ctrl or the command key (which is
    // also how browsers report a pinch) it zooms about the pointer.
    canvas.addEventListener("wheel", (e) => {
      if (!this.view) return;
      if (!e.ctrlKey && !e.metaKey) { this.onPlainScroll(); return; }
      e.preventDefault();
      this.zoom(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.004)), e.offsetX, e.offsetY);
    }, { passive: false });
    canvas.addEventListener("pointerdown", (e) => {
      if (!this.view) return;
      this.drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); canvas.classList.add("drag");
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!this.view) return;
      if (this.drag) {
        this.view.cu -= (e.clientX - this.drag[0]) / this.view.s; this.view.cv += (e.clientY - this.drag[1]) / this.view.s;
        this.drag = [e.clientX, e.clientY]; this.draw();
      } else this.report(e.offsetX, e.offsetY);
    });
    const end = () => { this.drag = null; canvas.classList.remove("drag"); };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("pointerleave", () => this.hover(""));
    canvas.addEventListener("dblclick", () => this.fit());
    new ResizeObserver(() => this.draw()).observe(canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
  }

  get ax() { return { xy: [0, 1, 2], xz: [0, 2, 1], yz: [1, 2, 0] }[this.plane]; }
  lines(d) { return this.pv.lines[AX[d]]; }

  set(pv) {
    this.pv = pv; this.view = null; this.colors = new Map();
    if (pv) for (const o of pv.objects) if (!o.metal && !this.colors.has(o.material)) this.colors.set(o.material, DIELECTRIC[this.colors.size % DIELECTRIC.length]);
    this.draw();
  }

  /** The drawn rectangle of the cut plane: the domain with its absorbing layers. */
  extent() {
    const [a, b] = this.ax, la = this.lines(a), lb = this.lines(b), A = this.pv.absorber;
    return [la[0] - A[AX[a]][0], la[la.length - 1] + A[AX[a]][1], lb[0] - A[AX[b]][0], lb[lb.length - 1] + A[AX[b]][1]];
  }

  fit() {
    if (!this.pv || !this.cv.clientWidth) return;
    const [u0, u1, v0, v1] = this.extent(), m = 40;
    this.view = { s: Math.min((this.cv.clientWidth - 2 * m) / (u1 - u0), (this.cv.clientHeight - 2 * m) / (v1 - v0)),
                  cu: (u0 + u1) / 2, cv: (v0 + v1) / 2 };
    this.draw();
  }

  X(u) { return this.cv.clientWidth / 2 + (u - this.view.cu) * this.view.s; }
  Y(v) { return this.cv.clientHeight / 2 - (v - this.view.cv) * this.view.s; }
  U(x) { return this.view.cu + (x - this.cv.clientWidth / 2) / this.view.s; }
  V(y) { return this.view.cv - (y - this.cv.clientHeight / 2) / this.view.s; }

  zoom(f, x = this.cv.clientWidth / 2, y = this.cv.clientHeight / 2) {
    if (!this.view) return;
    const u = this.U(x), v = this.V(y), [u0, u1] = this.extent();
    const least = 0.2 * this.cv.clientWidth / (u1 - u0);
    this.view.s = Math.min(Math.max(this.view.s * f, least), least * 2e4);
    this.view.cu = u - (x - this.cv.clientWidth / 2) / this.view.s;
    this.view.cv = v + (y - this.cv.clientHeight / 2) / this.view.s;
    this.draw();
  }

  report(x, y) {
    const [a, b] = this.ax, u = this.U(x), v = this.V(y), unit = this.pv.unit;
    const cell = (lines, w) => {
      if (w < lines[0] || w > lines[lines.length - 1]) return null;
      let lo = 0, hi = lines.length - 1;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (lines[mid] <= w) lo = mid; else hi = mid; }
      return lines[hi] - lines[lo];
    };
    const cells = !this.pv.report.solver;
    const ca = cells ? cell(this.lines(a), u) : null, cb = cells ? cell(this.lines(b), v) : null;
    let text = `${AX[a]} = ${num(u)}, ${AX[b]} = ${num(v)} ${unit}`;
    if (ca !== null && cb !== null) text += ` · ${t("c.mesh.cell")} ${num(ca, 3)} × ${num(cb, 3)} ${unit}`;
    this.hover(text);
  }

  color(name) { return name.startsWith("--") ? css(name) : name; }

  hatch(g, ink, back) {
    const p = document.createElement("canvas");
    p.width = p.height = 8;
    const c = p.getContext("2d");
    c.fillStyle = back; c.fillRect(0, 0, 8, 8);
    c.strokeStyle = ink; c.globalAlpha = 0.35; c.lineWidth = 1;
    c.beginPath(); c.moveTo(0, 8); c.lineTo(8, 0); c.moveTo(-2, 2); c.lineTo(2, -2); c.moveTo(6, 10); c.lineTo(10, 6); c.stroke();
    return g.createPattern(p, "repeat");
  }

  path(g, sh) {
    g.beginPath();
    if (sh.kind === "rect") g.rect(this.X(sh.u0), this.Y(sh.v1), (sh.u1 - sh.u0) * this.view.s, (sh.v1 - sh.v0) * this.view.s);
    else if (sh.kind === "circle") g.arc(this.X(sh.u), this.Y(sh.v), sh.r * this.view.s, 0, 2 * Math.PI);
    else if (sh.kind === "poly") for (const loop of sh.loops) { loop.forEach(([u, v], i) => (i ? g.lineTo(this.X(u), this.Y(v)) : g.moveTo(this.X(u), this.Y(v)))); g.closePath(); }
    else if (sh.kind === "line") { g.moveTo(this.X(sh.u0), this.Y(sh.v0)); g.lineTo(this.X(sh.u1), this.Y(sh.v1)); }
    else g.arc(this.X(sh.u), this.Y(sh.v), 4, 0, 2 * Math.PI);
  }

  /** Fill a cut shape with a colour over what lies beneath, or stroke it when it is a sheet seen edge-on. */
  paint(g, sh, color, alpha, back) {
    this.path(g, sh);
    if (sh.kind === "line") { g.strokeStyle = color; g.lineWidth = 3; g.stroke(); return; }
    if (sh.kind === "dot") { g.fillStyle = color; g.fill(); return; }
    if (back) { g.fillStyle = back; g.fill("evenodd"); }
    g.globalAlpha = alpha; g.fillStyle = color; g.fill("evenodd"); g.globalAlpha = 1;
    g.strokeStyle = color; g.lineWidth = 1; g.stroke();
  }

  draw() {
    const cv = this.cv, w = cv.clientWidth, h = cv.clientHeight, dpr = window.devicePixelRatio || 1;
    if (!w || !h) return;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    if (!this.pv) return;
    if (!this.view) { this.fit(); return; }
    const ink = css("--ink"), surface = css("--surface"), back = css("--surface-2"), port = css("--s2"), mon = css("--good");
    const [a, b, n] = this.ax, pv = this.pv, la = this.lines(a), lb = this.lines(b), s = this.view.s;
    const [u0, u1, v0, v1] = this.extent();
    const dom = [la[0], la[la.length - 1], lb[0], lb[lb.length - 1]];
    const tol = 1e-9 * Math.max(dom[1] - dom[0], dom[3] - dom[2]);

    g.fillStyle = this.hatch(g, ink, back);
    g.fillRect(this.X(u0), this.Y(v1), (u1 - u0) * s, (v1 - v0) * s);
    g.fillStyle = surface;
    g.fillRect(this.X(dom[0]), this.Y(dom[3]), (dom[1] - dom[0]) * s, (dom[3] - dom[2]) * s);

    // the objects, in their order: a later one covers an earlier one. Clipped to the drawn extent
    g.save();
    g.beginPath(); g.rect(this.X(u0), this.Y(v1), (u1 - u0) * s, (v1 - v0) * s); g.clip();
    for (const o of pv.objects) {
      for (const sh of cutObject(o, a, b, n, this.pos, tol)) {
        if (o.metal) this.paint(g, sh, ink, sh.flat ? 0.5 : 0.8, sh.flat ? null : surface);
        else this.paint(g, sh, this.color(this.colors.get(o.material)), 0.4, surface);
      }
    }
    g.restore();

    if (this.grid && !pv.report.solver) {            // finite elements have no lines
      g.strokeStyle = ink; g.globalAlpha = 0.3; g.lineWidth = 0.5;
      g.beginPath();
      for (const u of la) { const x = Math.round(this.X(u)) + 0.5; if (x >= -1 && x <= w + 1) { g.moveTo(x, this.Y(dom[3])); g.lineTo(x, this.Y(dom[2])); } }
      for (const v of lb) { const y = Math.round(this.Y(v)) + 0.5; if (y >= -1 && y <= h + 1) { g.moveTo(this.X(dom[0]), y); g.lineTo(this.X(dom[1]), y); } }
      g.stroke(); g.globalAlpha = 1;
    }

    // the walls of the domain: a conducting wall is a heavy line, a periodic side a dashed one
    const bnd = pv.description.boundaries;
    const side = (kind, x0, y0, x1, y1) => {
      if (!["pec", "pmc", "periodic"].includes(kind)) return;
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1);
      g.strokeStyle = kind === "periodic" ? css("--accent") : ink; g.lineWidth = kind === "periodic" ? 1.5 : 3;
      g.setLineDash(kind === "periodic" ? [6, 4] : []); g.stroke(); g.setLineDash([]);
    };
    side(bnd[AX[a]][0], this.X(dom[0]), this.Y(dom[2]), this.X(dom[0]), this.Y(dom[3]));
    side(bnd[AX[a]][1], this.X(dom[1]), this.Y(dom[2]), this.X(dom[1]), this.Y(dom[3]));
    side(bnd[AX[b]][0], this.X(dom[0]), this.Y(dom[2]), this.X(dom[1]), this.Y(dom[2]));
    side(bnd[AX[b]][1], this.X(dom[0]), this.Y(dom[3]), this.X(dom[1]), this.Y(dom[3]));

    const half = (c, size) => [c.map((x, i) => x - size[i] / 2), c.map((x, i) => x + size[i] / 2)];
    // a plane across the whole cell at a position along an axis: a plane wave, a diffraction monitor
    const across = (axis, at) => {
      const d = AX.indexOf(axis);
      g.beginPath();
      if (d === a) { g.moveTo(this.X(at), this.Y(dom[2])); g.lineTo(this.X(at), this.Y(dom[3])); }
      else if (d === b) { g.moveTo(this.X(dom[0]), this.Y(at)); g.lineTo(this.X(dom[1]), this.Y(at)); }
      g.stroke();
    };
    // an arrow from a point of the screen, in the colour set
    const arrow = (x0, y0, du, dv) => {
      const x1 = x0 + 36 * du, y1 = y0 - 36 * dv, len = Math.hypot(du, dv) || 1, ex = du / len, ey = -dv / len;
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
      g.beginPath(); g.moveTo(x1 + 5 * ex, y1 + 5 * ey);
      g.lineTo(x1 - 5 * ex - 5 * ey, y1 - 5 * ey + 5 * ex); g.lineTo(x1 - 5 * ex + 5 * ey, y1 - 5 * ey - 5 * ex);
      g.closePath(); g.fill();
    };
    for (const m of pv.monitors) {
      if (m.type === "diffraction") {
        g.strokeStyle = mon; g.lineWidth = 2; g.setLineDash([5, 4]); across(m.axis, m.position); g.setLineDash([]);
        continue;
      }
      if (!m.center || !m.size) continue;
      const [lo, hi] = half(m.center, m.size);
      for (const sh of cutBox(lo, hi, a, b, n, this.pos, tol)) {
        this.path(g, sh); g.strokeStyle = mon; g.lineWidth = 2; g.setLineDash([5, 4]); g.stroke(); g.setLineDash([]);
      }
    }
    for (const src of pv.sources) {
      g.strokeStyle = port; g.fillStyle = port; g.lineWidth = 2.5;
      if (src.type === "dipole") {
        if (Math.abs(src.center[n] - this.pos) <= tol) { g.beginPath(); g.arc(this.X(src.center[a]), this.Y(src.center[b]), 4.5, 0, 2 * Math.PI); g.fill(); }
      } else {
        const d = AX.indexOf(src.axis);
        let start = src.position;
        if (src.box) {                    // a wave that fills a box only: its outline, the arrow where the wave enters
          const [lo, hi] = half(src.box.center, src.box.size);
          start = src.direction === "-" ? hi[d] : lo[d];
          for (const sh of cutBox(lo, hi, a, b, n, this.pos, tol)) { this.path(g, sh); g.stroke(); }
        } else across(src.axis, src.position);
        if (d === n) continue;
        // the way the wave travels: an arrow from the middle of its plane or of the beam, tilted where it arrives at an angle
        const th = (src.angle || 0) * Math.PI / 180, along = (src.direction === "-" ? -1 : 1) * Math.cos(th);
        const turn = (src.towards * Math.PI) / 180, first = d === 0 ? 1 : 0;      // in degrees, or NaN for an axis
        const tilt = (ax) => Math.sin(th) * (Number.isNaN(turn) ? +(src.towards === AX[ax])
          : ax === first ? Math.cos(turn) : Math.sin(turn));
        const [du, dv] = d === a ? [along, tilt(b)] : [tilt(a), along];
        const [mu, mv] = src.type === "gaussian_beam" ? [src.center[a], src.center[b]] : [(dom[0] + dom[1]) / 2, (dom[2] + dom[3]) / 2];
        const x0 = this.X(d === a ? start : mu), y0 = this.Y(d === b ? start : mv);
        arrow(x0, y0, du, dv);
      }
    }
    for (const [p, color] of [...pv.elements.map((e) => [e, ELEMENT]), ...pv.ports.map((q) => [q, port])]) {
      const [lo, hi] = half(p.center, p.size);
      for (const sh of cutBox(lo, hi, a, b, n, this.pos, tol)) {
        if (sh.kind === "rect") this.paint(g, sh, color, 0.55, null);
        else { this.path(g, sh); g.strokeStyle = color; g.fillStyle = color; g.lineWidth = 4; if (sh.kind === "dot") g.fill(); else g.stroke(); }
        const way = p.type === "wave" ? p.size.indexOf(0) : n;         // a wave port: where its wave enters
        if (way !== n) {
          const s1 = p.direction === "-" ? -1 : 1;
          g.lineWidth = 2.5; arrow(this.X(p.center[a]), this.Y(p.center[b]), way === a ? s1 : 0, way === b ? s1 : 0);
        }
        const [x, y] = sh.kind === "dot" ? [this.X(sh.u), this.Y(sh.v)] : [this.X(sh.u1), this.Y(sh.v1)];
        g.font = "600 12px system-ui, sans-serif"; g.textAlign = "left"; g.textBaseline = "bottom";
        g.lineJoin = "round"; g.lineWidth = 3; g.strokeStyle = surface; g.strokeText(p.name, x + 6, y - 4);   // legible over a conductor
        g.fillStyle = color; g.fillText(p.name, x + 6, y - 4);
      }
    }

    // scales along the lower and the left edge
    const step = niceStep(70 / s);
    g.font = "11px system-ui, sans-serif"; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--axis"); g.lineWidth = 1;
    g.textAlign = "center"; g.textBaseline = "bottom";
    for (let u = Math.ceil(this.U(0) / step) * step; u <= this.U(w); u += step) {
      const x = this.X(u);
      g.beginPath(); g.moveTo(x, h); g.lineTo(x, h - 5); g.stroke();
      g.fillText(num(Math.abs(u) < step * 1e-9 ? 0 : u, 6), x, h - 6);
    }
    g.textAlign = "left"; g.textBaseline = "middle";
    for (let v = Math.ceil(this.V(h) / step) * step; v <= this.V(0); v += step) {
      const y = this.Y(v);
      g.beginPath(); g.moveTo(0, y); g.lineTo(5, y); g.stroke();
      g.fillText(num(Math.abs(v) < step * 1e-9 ? 0 : v, 6), 8, y);
    }
    g.textAlign = "right"; g.textBaseline = "top"; g.font = "12px system-ui, sans-serif";
    g.fillText(`${AX[a]} → , ${AX[b]} ↑  (${pv.unit})`, w - 8, 8);
  }
}

let hintTimer = 0;
function zoomHint() {
  const hint = $("zoom-hint");
  hint.textContent = t(/Mac|iPhone|iPad/.test(navigator.platform) ? "c.mesh.hint.mac" : "c.mesh.hint");
  hint.classList.add("on");
  clearTimeout(hintTimer);
  hintTimer = setTimeout(() => hint.classList.remove("on"), 1600);
}
const viewer = new Viewer($("mesh-canvas"), (text) => { $("mesh-hover").textContent = text; }, zoomHint);
const slices = {};          // plane -> {positions, index}

// The same model in three dimensions (view3d.js). It shares the slider with the cut viewer: the
// model is opened across an axis at the position of the cut of that axis.
const CUT_PLANE = ["yz", "xz", "xy"];        // the plane of the cut viewer across x, y and z
let space = false;                           // the 3D view is the one shown
let cutAxis = null;                          // the axis the 3D view is opened along: 0, 1, 2 or null
let lookAfresh = true;                       // the 3D view has yet to be turned to this model

/** What the pointer is on in the 3D view, in words. */
function named(item) {
  if (!item) return "";
  const unit = viewer.pv.unit;
  const span = (lo, hi) => AX.split("").map((a, d) => (hi[d] > lo[d] ? `${a} ${num(lo[d])} … ${num(hi[d])}` : `${a} ${num(lo[d])}`)).join(", ");
  const box = (c, size) => span(c.map((x, d) => x - size[d] / 2), c.map((x, d) => x + size[d] / 2));
  if (item.kind === "object") return `${item.object.name} · ${item.object.material} · ${span(item.object.lo, item.object.hi)} ${unit}`;
  if (item.kind === "element") return `${t("c.leg.element")} ${item.element.name} · ${box(item.element.center, item.element.size)} ${unit}`;
  if (item.kind === "port") return `${t("c.leg.port")} ${item.port.name} · ${box(item.port.center, item.port.size)} ${unit}`;
  if (item.kind === "source" && item.source.center) return `${t("c.leg.source")} · ${span(item.source.center, item.source.center)} ${unit}`;
  return "";
}
const view3d = new View3D($("mesh-canvas-3d"), $("mesh-overlay-3d"), {
  css, cutObject, element: ELEMENT, onHover: (item) => { $("mesh-hover").textContent = named(item); },
});
if (!view3d.ok) $("plane-3d").classList.add("hide");      // a browser without WebGL keeps the three cuts

function slicePositions(pv, n) {
  const lines = pv.lines[AX[n]], out = [];
  for (let i = 0; i < lines.length; i++) {
    out.push(lines[i]);
    if (i + 1 < lines.length) out.push((lines[i] + lines[i + 1]) / 2);
  }
  return out;
}

function nearest(positions, value) {
  let best = 0;
  positions.forEach((p, i) => { if (Math.abs(p - value) < Math.abs(positions[best] - value)) best = i; });
  return best;
}

/** Where each of the three cuts starts: through the first port, else through the highest sheet, else the middle. */
function defaultSlices(pv) {
  for (const plane of ["xy", "xz", "yz"]) {
    const n = { xy: 2, xz: 1, yz: 0 }[plane], positions = slicePositions(pv, n);
    let want = (positions[0] + positions[positions.length - 1]) / 2;
    const sheets = pv.objects.filter((o) => o.metal && o.shape === "box" && o.hi[n] - o.lo[n] === 0);
    if (sheets.length) want = Math.max(...sheets.map((o) => o.lo[n]));
    else if (pv.ports.length) want = pv.ports[0].center[n];
    else if (pv.objects.length) want = (pv.objects[0].lo[n] + pv.objects[0].hi[n]) / 2;
    if (plane !== "xy" && pv.ports.length) want = pv.ports[0].center[n];
    slices[plane] = { positions, index: nearest(positions, want) };
  }
}

/** The plane the slider moves: that of the cut viewer, or in 3D the one the model is opened along (null: whole). */
function sliderPlane() { return space ? (cutAxis === null ? null : CUT_PLANE[cutAxis]) : viewer.plane; }

function applySlice() {
  if (!viewer.pv) return;   // no model yet: the buttons only remember the choice
  const plane = sliderPlane(), at = (name) => slices[name].positions[slices[name].index];
  $("slice-box").classList.toggle("hide", plane === null);
  if (plane !== null) {
    $("slice").max = slices[plane].positions.length - 1;
    $("slice").value = slices[plane].index;
    $("slice-label").textContent = `${AX[CUT_PLANE.indexOf(plane)]} = ${num(at(plane), 5)} ${viewer.pv.unit}`;
  }
  viewer.pos = at(viewer.plane);
  if (space) view3d.setCut(cutAxis, cutAxis === null ? 0 : at(plane));
}

/** Show the cut viewer or the 3D view, with the controls of the one shown. */
function showView() {
  document.querySelectorAll("#planes button").forEach((b) => b.classList.toggle("on", b.dataset.p === (space ? "3d" : viewer.plane)));
  $("mesh-canvas").classList.toggle("hide", space);
  for (const id of ["mesh-canvas-3d", "mesh-overlay-3d", "cut-box", "looks"]) $(id).classList.toggle("hide", !space);
  const help = $("mesh-help");
  help.setAttribute("data-i18n", space ? "c.mesh.help3d" : "c.mesh.help");
  help.textContent = t(help.getAttribute("data-i18n"));
  $("mesh-hover").textContent = "";
  if (!viewer.pv) return;
  applySlice();
  if (!space) viewer.fit();
  else if (lookAfresh) { lookAfresh = false; view3d.look("iso"); } else view3d.draw();
}

$("slice").addEventListener("input", () => { slices[sliderPlane()].index = +$("slice").value; applySlice(); if (!space) viewer.draw(); });
document.querySelectorAll("#planes button").forEach((b) => b.addEventListener("click", () => {
  space = b.dataset.p === "3d";
  if (!space) viewer.plane = b.dataset.p;
  showView();
}));
document.querySelectorAll("#cut-axes button").forEach((b) => b.addEventListener("click", () => {
  cutAxis = b.dataset.c ? AX.indexOf(b.dataset.c) : null;
  document.querySelectorAll("#cut-axes button").forEach((x) => x.classList.toggle("on", x === b));
  applySlice();
}));
document.querySelectorAll("#looks button").forEach((b) => b.addEventListener("click", () => view3d.look(b.dataset.v)));
$("show-grid").addEventListener("change", () => { viewer.grid = view3d.grid = $("show-grid").checked; viewer.draw(); view3d.draw(); });
$("fit").addEventListener("click", () => (space ? view3d.fit() : viewer.fit()));
$("zoom-in").addEventListener("click", () => (space ? view3d : viewer).zoom(1.5));
$("zoom-out").addEventListener("click", () => (space ? view3d : viewer).zoom(1 / 1.5));

function renderMesh(fresh) {
  const st = S.state, pv = st && st.preview;
  $("mesh-error").classList.toggle("hide", !(st && st.error));
  $("mesh-error").textContent = st && st.error ? t("c.mesh.error", { error: st.error }) : "";
  $("mesh-empty").classList.toggle("hide", !!pv || !!(st && st.error));
  $("mesh-body").classList.toggle("hide", !pv);
  $("patch-form").open = !pv;
  if (!pv) { viewer.set(null); view3d.set(null); return; }
  if (fresh || viewer.pv !== pv) {
    const keep = viewer.pv && fresh !== "new" ? { ...slices } : null;
    viewer.pv = pv;
    defaultSlices(pv);
    if (keep) for (const plane of Object.keys(keep)) {       // stay where the user was looking
      slices[plane].index = nearest(slices[plane].positions, keep[plane].positions[keep[plane].index]);
    }
    viewer.set(pv);
    const size = AX.split("").map((a) => num(pv.lines[a][pv.lines[a].length - 1] - pv.lines[a][0])).join(" × ");
    view3d.caption = `${t("c.mesh.domain")} ${size} ${pv.unit}`;
    view3d.set(pv, (material) => viewer.color(viewer.colors.get(material)));
    if (!keep) lookAfresh = true;                            // another model: turn the 3D view to it
    showView();
  }
  const r = pv.report, unit = pv.unit, stats = $("mesh-stats");
  stats.replaceChildren();
  const row = (k, v) => stats.append(node("dt", { text: k }), node("dd", { text: v }));
  for (const b of $("solvers").children) b.classList.toggle("on", b.dataset.s === (r.solver || "fdtd"));
  $("solvers").parentElement.classList.toggle("hide", !!pv.description.modes);      // no field is solved for
  $("show-grid").parentElement.classList.toggle("hide", !!r.solver);      // finite elements have no lines
  if (r.solver) {
    row(t("c.stat.solver"), t("c.stat.solver.v", { order: r.order }));
    row(t("c.stat.solutions"), t(r.solutions.all ? "c.stat.solutions.all" : "c.stat.solutions.some", { n: r.solutions.frequencies.toLocaleString() }));
    const e = r.expected, on = e && (S.info.engine === "cpu" && !S.info.nodes ? e.cpu : e.gpu);
    if (e) {
      row(t("c.stat.tets"), t("c.stat.tets.v", { n: e.tetrahedra.toLocaleString(), u: e.unknowns.toLocaleString() }));
      row(t("c.stat.expected"), t("c.stat.expected.v", { gb: num(on.memory_bytes / 1e9, 2), time: on.seconds < 90 ? t("c.stat.seconds", { s: num(Math.max(1, on.seconds), 2) }) : t("c.stat.minutes", { m: num(on.seconds / 60, 2) }), n: e.solutions }));
    } else row(t("c.stat.expected"), t("c.stat.expected.none"));
  } else {
    row(t("c.stat.cells"), `${r.cells.join(" × ")} = ${r.total_cells.toLocaleString()}  (${t("c.stat.withpml", { n: r.total_cells_with_absorber.toLocaleString() })})`);
    AX.split("").forEach((a, i) => row(t("c.stat.step", { a }), `${num(r.min_step[i], 3)} – ${num(r.max_step[i], 3)} ${unit}`));
    row(t("c.stat.ratio"), num(Math.max(...r.max_ratio), 3));
    if (r.time_steps) row(t("c.stat.time"), t("c.stat.time.v", { dt: num(r.time_step * 1e12, 3), n: r.time_steps.toLocaleString() }));
  }
  if (r.runs > 1) row(t("c.stat.runs"), String(r.runs));

  const lg = $("mesh-legend");
  lg.replaceChildren();
  const chip = (label, color, shape) => {
    const sp = node("span"), i = node("i");
    i.style.background = color;
    if (shape === "line") { i.style.height = "3px"; i.style.width = "16px"; i.style.borderRadius = "0"; i.style.verticalAlign = "3px"; }
    sp.append(i, document.createTextNode(label));
    lg.append(sp);
  };
  for (const [name, c] of viewer.colors) chip(name, viewer.color(c));
  if (pv.objects.some((o) => o.metal)) chip(t("c.leg.metal"), css("--ink"));
  if (pv.ports.length) chip(t("c.leg.port"), css("--s2"), "line");
  if (pv.elements.length) chip(t("c.leg.element"), ELEMENT, "line");
  if (pv.sources.length) chip(t("c.leg.source"), css("--s2"), "line");
  if (pv.monitors.length) chip(t("c.leg.monitor"), css("--good"), "line");
  chip(t("c.leg.pml"), css("--axis"));

  const warn = $("mesh-warn");
  warn.classList.toggle("hide", !pv.warnings.length);
  warn.replaceChildren(node("b", { text: t("c.mesh.warn") }), node("ul", { class: "plain" }, ...pv.warnings.map((x) => node("li", { text: x }))));
  $("mesh-notes").replaceChildren(...pv.notes.map((x) => node("li", { text: x })));
}

/** The same model for the other solver. What only one of the two has an entry for is left out. */
$("solvers").addEventListener("click", async (ev) => {
  const b = ev.target.closest("button"), note = $("solver-note");
  if (!b || b.classList.contains("on")) return;
  note.classList.remove("bad");
  note.textContent = t("c.patch.wait");
  try {
    S.state = await api("POST", `api/projects/${S.project}/solver`, { solver: b.dataset.s });
    renderProjects(); renderWork(true);
    note.textContent = S.state.left_out.length ? t("c.solver.left", { keys: S.state.left_out.join(", ") }) : "";
  } catch (e) { note.textContent = e.message; note.classList.add("bad"); }
});

// ---------------------------------------------------------------------------------------------
// The description as text
// ---------------------------------------------------------------------------------------------
/** JSON with one key per line, where a list of plain values (a position, a size) stays on one line. */
function pretty(value, indent = "") {
  const flat = (v) => v === null || typeof v !== "object" || (Array.isArray(v) && v.every((x) => x === null || typeof x !== "object"));
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  const inner = indent + "  ";
  if (Array.isArray(value)) {
    if (value.every(flat)) return "[" + value.map((v) => (Array.isArray(v) ? "[" + v.map((x) => JSON.stringify(x)).join(", ") + "]" : JSON.stringify(v))).join(", ") + "]";
    return "[\n" + value.map((v) => inner + pretty(v, inner)).join(",\n") + "\n" + indent + "]";
  }
  const keys = Object.keys(value);
  if (!keys.length) return "{}";
  return "{\n" + keys.map((k) => `${inner}${JSON.stringify(k)}: ${pretty(value[k], inner)}`).join(",\n") + "\n" + indent + "}";
}

function renderJson() {
  $("json-text").value = S.state && S.state.description ? pretty(S.state.description) : "";
  $("json-note").textContent = "";
}

$("json-apply").addEventListener("click", async () => {
  const note = $("json-note");
  note.classList.remove("bad");
  let description;
  try { description = JSON.parse($("json-text").value); } catch (e) {
    note.textContent = t("c.json.bad", { error: e.message }); note.classList.add("bad"); return;
  }
  note.textContent = t("c.patch.wait");
  try {
    S.state = await api("POST", `api/projects/${S.project}/description`, { description });
    renderProjects(); renderWork(true);
    note.textContent = S.state.error ? "" : t("c.json.ok");
  } catch (e) { note.textContent = e.message; note.classList.add("bad"); }
});

// ---------------------------------------------------------------------------------------------
// Starting points that need no language model
// ---------------------------------------------------------------------------------------------
async function startFrom(path, body, note) {
  note.classList.remove("bad");
  note.textContent = t("c.patch.wait");
  try {
    const out = await api("POST", `api/projects/${S.project}/${path}`, body);
    S.state = out;
    renderProjects(); renderWork("new");
    note.textContent = out.design ? t("c.patch.done", { w: out.design.width, l: out.design.length, y: out.design.feed_offset }) : "";
    setWork("mesh");
  } catch (e) { note.textContent = e.message; note.classList.add("bad"); }
}

const IMPORT_BYTES = 48 << 20;                               // what the server takes: MAX_BYTES of openem.ui.importing

/** Of a saved COMSOL model (.mph, a zip archive) an archive with what the import reads: the solutions and the
 *  meshes, which are most of it, stay here. Whatever does not look like such an archive is left as it is. */
async function slim(f) {
  const part = async (from, size) => new DataView(await f.slice(from, from + size).arrayBuffer());
  const last = Math.min(f.size, 65557), tail = await part(f.size - last, last);
  let end = last - 22;                                       // the record that closes the archive
  while (end >= 0 && tail.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) return f;
  const list = await part(tail.getUint32(end + 16, true), tail.getUint32(end + 12, true));
  const bodies = [], rows = [], close = new DataView(new ArrayBuffer(22));
  let at = 0;
  for (let p = 0, more; p + 46 <= list.byteLength; p += more) {
    if (list.getUint32(p, true) !== 0x02014b50) return f;
    const name = new Uint8Array(list.buffer, p + 46, list.getUint16(p + 28, true));
    more = 46 + name.length + list.getUint16(p + 30, true) + list.getUint16(p + 32, true);
    if (!/^(fileversion|modelinfo\.xml|dmodel\.xml|geometry\d*\.mphbin)$/.test(new TextDecoder().decode(name))) continue;
    const row = list.buffer.slice(p, p + 46), entry = new DataView(row), from = entry.getUint32(42, true);
    const before = await part(from, 30), size = entry.getUint32(20, true);
    if (before.byteLength < 30 || from === 0xffffffff || size === 0xffffffff) return f;
    const skip = 30 + before.getUint16(26, true) + before.getUint16(28, true);
    entry.setUint16(8, entry.getUint16(8, true) & ~8, true);  // the sizes stand in the heads, not behind the data
    entry.setUint16(30, 0, true);                            // no extra fields and no comment
    entry.setUint16(32, 0, true);
    entry.setUint32(42, at, true);
    const head = new DataView(new ArrayBuffer(30));
    head.setUint32(0, 0x04034b50, true);
    new Uint8Array(head.buffer).set(new Uint8Array(row, 6, 24), 4);
    bodies.push(head.buffer, name, f.slice(from + skip, from + skip + size));
    rows.push(row, name);
    at += 30 + name.length + size;
  }
  close.setUint32(0, 0x06054b50, true);
  close.setUint16(8, rows.length / 2, true);
  close.setUint16(10, rows.length / 2, true);
  close.setUint32(12, rows.reduce((n, r) => n + r.byteLength, 0), true);
  close.setUint32(16, at, true);
  return new Blob([...bodies, ...rows, close.buffer]);
}

/** A file as it goes to the server: a binary one in base64, any other as text. */
async function sent(f) {
  if (!/\.(mph|mphbin)$/i.test(f.name)) return { name: f.name, text: await f.text() };
  const bytes = new Uint8Array(await (/\.mph$/i.test(f.name) ? await slim(f) : f).arrayBuffer());
  let all = "";
  for (let i = 0; i < bytes.length; i += 32768) all += String.fromCharCode(...bytes.subarray(i, i + 32768));
  return { name: f.name, data: btoa(all) };
}

/** The files of a project of another program. The server converts them in the background, as it answers a
 *  message, and the report becomes a part of the chat. */
$("import-go").addEventListener("click", async () => {
  const note = $("import-note"), files = [...$("import-files").files];
  note.classList.toggle("bad", !files.length);
  note.textContent = t(files.length ? "c.import.wait" : "c.import.none");
  if (!files.length || S.busy || chatSide().pending) return;
  const project = S.project, lo = +$("import-lo").value, hi = +$("import-hi").value;
  S.busy = true;
  S.chat = "setup";
  $("import-go").disabled = true;
  renderChat(files.map((f) => f.name).join(", "));
  try {
    const before = S.state.chat.length;
    const sending = await Promise.all(files.map(sent));
    if (sending.reduce((n, f) => n + (f.data || f.text).length, 0) > IMPORT_BYTES) throw new Error(t("c.import.large"));
    const body = { study: +$("import-study").value || 1, partial: $("import-partial").checked, band_ghz: lo && hi ? [lo, hi] : [],
                   design: $("import-design").value, materials: $("import-materials").value,
                   files: sending };
    const state = await api("POST", `api/projects/${project}/import`, body);
    if (S.project === project) {
      S.state = state;
      renderProjects();
      renderWork("new");
      if (!state.pending && state.chat.length === before) throw new Error(t("c.chat.lost"));
    }
    note.textContent = "";
  } catch (e) { note.textContent = e.message; note.classList.add("bad"); }
  $("import-go").disabled = false;
  S.busy = false;
  renderChat();
  followChat();
});

$("patch-go").addEventListener("click", () => startFrom("patch", {
  frequency_ghz: +$("pf").value, permittivity: +$("per").value, thickness_mm: +$("ph").value, loss_tangent: +$("ptan").value,
}, $("patch-note")));
$("example-go").addEventListener("click", () => startFrom("example", { name: "line_fed_patch" }, $("patch-note")));

// ---------------------------------------------------------------------------------------------
// Runs and results
// ---------------------------------------------------------------------------------------------
function ticks(lo, hi, n = 5) {
  if (!(hi > lo)) return [lo];
  const step = niceStep((hi - lo) / n), out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

/**
 * A line chart: series [{x, y, color, dashed, name, wrap}], axis labels, an optional fixed y range,
 * and in ``units`` the units of the two axes for the read-out (x, y) and the y ticks of a fixed
 * range that wants its own (yticks). The pointer over it reads every curve at the
 * nearest sample; dragging across it shows that part of the x axis, a double click all of it again.
 * A series with ``wrap`` (360 for a phase) is not joined across a jump of more than half of it.
 * Returns {svg}: the element to put on the page.
 */
function chart(series, xlabel, ylabel, ylim, units = {}) {
  const readout = node("div", { class: "readout" }), holder = node("div", { class: "chart" });
  const xs = series.flatMap((s) => s.x), whole = [Math.min(...xs), Math.max(...xs)];
  let range = whole;
  const draw = () => {
    const [x0, x1] = range, seen = (s, i) => s.x[i] >= x0 && s.x[i] <= x1 && Number.isFinite(s.y[i]);
    const ys = series.flatMap((s) => s.y.filter((_, i) => seen(s, i)));
    let [y0, y1] = ylim || (ys.length ? [Math.min(...ys), Math.max(...ys)] : [0, 0]);
    if (!(y1 > y0)) { y0 -= 1; y1 += 1; }
    const yt = units.yticks || ticks(y0, y1, 5);
    if (!ylim) { y0 = Math.min(y0, yt[0]); y1 = Math.max(y1, yt[yt.length - 1]); }
    const unit = (u) => (!u ? "" : u.startsWith("°") ? u : " " + u);
    const f = frame({ width: 560, height: 330, x: [x0, x1], y: [y0, y1], xlog: false, ylog: false,
      xticks: ticks(x0, x1, 6), yticks: yt.filter((v) => v >= y0 && v <= y1), xlabel, ylabel,
      xtick: (v) => num(v, 6), ytick: (v) => num(v, 6) });
    const yOf = (v) => f.Y(Math.min(Math.max(v, y0), y1));
    for (const s of series) {
      let pts = [], last = 0;
      const flush = () => { if (pts.length > 1) polyline(f, pts, s.color, s.dashed); pts = []; };
      s.x.forEach((x, i) => {
        if (!seen(s, i)) return;
        if (s.wrap && pts.length && Math.abs(s.y[i] - last) > s.wrap / 2) flush();
        pts.push([f.X(x), yOf(s.y[i])]);
        last = s.y[i];
      });
      flush();
    }
    // the read-out: a rule at the nearest sample with a dot on every curve, and the band of a drag
    const top = f.m.t, bottom = f.H - f.m.b, left = f.m.l, right = f.W - f.m.r;
    const band = el("rect", { y: top, height: bottom - top, visibility: "hidden", style: "fill:var(--accent);fill-opacity:0.14" });
    const mark = el("g", { visibility: "hidden" });
    const rule = el("line", { y1: top, y2: bottom, style: "stroke:var(--ink-2)", "stroke-dasharray": "3 3" });
    const dots = series.map((s) => el("circle", { r: 3.5, style: `fill:var(${s.color});stroke:var(--surface);stroke-width:1.5` }));
    mark.append(rule, ...dots);
    f.svg.append(band, mark);
    f.svg.classList.add("live");
    const place = (ev) => {              // the pointer in the units of the drawing, kept inside the plot
      const box = f.svg.getBoundingClientRect();
      return Math.min(right, Math.max(left, (ev.clientX - box.left) * f.W / box.width));
    };
    const value = (px) => x0 + (px - left) / (right - left) * (x1 - x0);
    let from = null;
    const read = (ev) => {
      const at = value(place(ev)), parts = [];
      let shown = null;
      series.forEach((s, k) => {
        let best = -1;
        s.x.forEach((x, i) => { if (seen(s, i) && (best < 0 || Math.abs(x - at) < Math.abs(s.x[best] - at))) best = i; });
        dots[k].setAttribute("visibility", best < 0 ? "hidden" : "inherit");
        if (best < 0) return;
        if (shown === null) shown = s.x[best];
        dots[k].setAttribute("cx", f.X(s.x[best]));
        dots[k].setAttribute("cy", yOf(s.y[best]));
        const swatch = node("i", {});
        swatch.style.background = `var(${s.color})`;
        parts.push(node("span", {}, swatch, `${s.name ? s.name + " " : ""}${num(s.y[best], 5)}${unit(units.y)}`));
      });
      if (shown === null) return;
      rule.setAttribute("x1", f.X(shown));
      rule.setAttribute("x2", f.X(shown));
      mark.setAttribute("visibility", "visible");
      readout.replaceChildren(node("span", { class: "at", text: `${num(shown, 6)}${unit(units.x)}` }), ...parts);
    };
    f.svg.addEventListener("pointermove", (ev) => {
      read(ev);
      if (from === null) return;
      const to = place(ev);
      band.setAttribute("x", Math.min(from, to));
      band.setAttribute("width", Math.abs(to - from));
      band.setAttribute("visibility", "visible");
    });
    f.svg.addEventListener("pointerleave", () => { if (from === null) { mark.setAttribute("visibility", "hidden"); readout.replaceChildren(); } });
    f.svg.addEventListener("pointerdown", (ev) => { from = place(ev); f.svg.setPointerCapture(ev.pointerId); ev.preventDefault(); });
    f.svg.addEventListener("pointerup", (ev) => {
      if (from === null) return;
      const a = value(Math.min(from, place(ev))), b = value(Math.max(from, place(ev))), wide = Math.abs(place(ev) - from) > 6;
      from = null;
      band.setAttribute("visibility", "hidden");
      // a drag wide enough to mean it, with at least two samples of some curve inside
      if (wide && series.some((s) => s.x.filter((x) => x >= a && x <= b).length > 1)) { range = [a, b]; draw(); }
    });
    f.svg.addEventListener("pointercancel", () => { from = null; band.setAttribute("visibility", "hidden"); });
    f.svg.addEventListener("dblclick", () => { if (range !== whole) { range = whole; draw(); } });
    readout.replaceChildren();
    holder.replaceChildren(f.svg, readout);
  };
  draw();
  return { svg: holder };
}

/**
 * A Smith chart of reflection coefficients: traces [{re, im, color, name, z0}] over the values x
 * (with their unit for the read-out). The pointer reads the nearest point of a trace: the
 * reflection coefficient, the impedance it stands for, and the standing-wave ratio. Without a z0
 * (a wave port) the impedance is relative to that of the guide.
 */
function smith(traces, x, xunit) {
  const W = 560, H = 400, cx = W / 2, cy = H / 2, R = 178;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", class: "live" });
  const at = (re, im) => [cx + R * re, cy - R * im];
  const clip = el("clipPath", { id: `smith-${++smithCount}` });
  clip.append(el("circle", { cx, cy, r: R }));
  svg.append(clip);
  const grid = el("g", { "clip-path": `url(#smith-${smithCount})`, fill: "none", style: "stroke:var(--grid)" });
  for (const r of [0.2, 0.5, 1, 2, 5]) {                       // circles of one resistance
    grid.append(el("circle", { cx: cx + R * r / (1 + r), cy, r: R / (1 + r) }));
    svg.append(el("text", { x: cx + R * (r - 1) / (r + 1) + 3, y: cy - 3, "font-size": 10, style: "fill:var(--muted)" }, String(r)));
  }
  for (const v of [0.2, 0.5, 1, 2, 5]) for (const sign of [1, -1]) {   // arcs of one reactance
    grid.append(el("circle", { cx: cx + R, cy: cy - sign * R / v, r: R / v }));
    const [gx, gy] = [(v * v - 1) / (v * v + 1), sign * 2 * v / (v * v + 1)];          // where the arc meets the rim
    svg.append(el("text", { x: cx + (R + 12) * gx, y: cy - (R + 12) * gy + 4, "text-anchor": "middle", "font-size": 10, style: "fill:var(--muted)" },
      (sign > 0 ? "+j" : "-j") + v));
  }
  grid.append(el("line", { x1: cx - R, y1: cy, x2: cx + R, y2: cy }));
  svg.append(grid, el("circle", { cx, cy, r: R, fill: "none", style: "stroke:var(--axis)", "stroke-width": 1.2 }));
  for (const tr of traces) {
    svg.append(el("polyline", { points: tr.re.map((re, i) => at(re, tr.im[i]).map((v) => v.toFixed(1)).join(",")).join(" "), fill: "none",
      style: `stroke:var(${tr.color})`, "stroke-width": 2, "stroke-linejoin": "round" }));
    const [sx, sy] = at(tr.re[0], tr.im[0]);                   // a ring where the trace starts
    svg.append(el("circle", { cx: sx, cy: sy, r: 4, style: `fill:var(--surface);stroke:var(${tr.color});stroke-width:2` }));
  }
  const dotAt = el("circle", { r: 4.5, visibility: "hidden", style: "stroke:var(--surface);stroke-width:1.5" });
  svg.append(dotAt);
  const readout = node("div", { class: "readout" });
  svg.addEventListener("pointermove", (ev) => {
    const box = svg.getBoundingClientRect(), px = (ev.clientX - box.left) * W / box.width, py = (ev.clientY - box.top) * H / box.height;
    let best = null;
    for (const tr of traces) tr.re.forEach((re, i) => {
      const [u, v] = at(re, tr.im[i]), d = (u - px) ** 2 + (v - py) ** 2;
      if (!best || d < best.d) best = { d, tr, i, u, v };
    });
    if (!best) return;
    const { tr, i } = best, re = tr.re[i], im = tr.im[i], mag = Math.hypot(re, im);
    const den = (1 - re) ** 2 + im * im, z0 = tr.z0 || 1, zr = z0 * (1 - re * re - im * im) / den, zi = z0 * 2 * im / den;
    dotAt.setAttribute("cx", best.u);
    dotAt.setAttribute("cy", best.v);
    dotAt.setAttribute("visibility", "visible");
    dotAt.style.fill = `var(${tr.color})`;
    const swatch = node("i", {});
    swatch.style.background = `var(${tr.color})`;
    readout.replaceChildren(node("span", { class: "at", text: `${num(x[i], 6)} ${xunit}` }), node("span", {}, swatch, tr.name),
      node("span", { text: `Γ ${num(mag, 3)} ∠ ${num(Math.atan2(im, re) * 180 / Math.PI, 4)}°` }),
      node("span", { text: `${tr.z0 ? "Z" : "Z / Z₀"} ${num(zr, 4)} ${zi < 0 ? "−" : "+"} j${num(Math.abs(zi), 4)}${tr.z0 ? " Ω" : ""}` }),
      node("span", { text: `${t("c.res.view.vswr")} ${mag < 1 ? num((1 + mag) / (1 - mag), 4) : "∞"}` }));
  });
  svg.addEventListener("pointerleave", () => { dotAt.setAttribute("visibility", "hidden"); readout.replaceChildren(); });
  return { svg: node("div", { class: "chart" }, svg, readout) };
}
let smithCount = 0;

/**
 * The S-parameters of a run in one of four views: magnitude, phase, and for what comes back at
 * the driven port itself the standing-wave ratio and the Smith chart. Another finished run of the
 * project can be laid under it as dashed curves in the same colours (not in the Smith chart).
 */
let sView = "db", sOther = "";
/** What a title says about the run a monitor belongs to: the driven port, or that several were. */
const ofRun = (e) => (e.run ? ` · ${e.run === "together" ? t("c.res.together") : e.run}` : "");
const otherRuns = new Map();              // results fetched for a comparison, by "project/run"
function sFigure(res, x, fu) {
  const colors = ["--s1", "--s2", "--s3", "--s4"];
  // of ports that are driven in one run every one has its active reflection
  const label = (c) => (res.together ? c.in : `S(${c.out}, ${c.in})`);
  const all = res.s.map((c, i) => ({ ...c, color: colors[i % 4], name: label(c) }));
  const back = all.filter((c) => c.out === c.in).map((c) => {
    const mag = c.db.map((v) => 10 ** (v / 20)), rad = c.phase.map((v) => v * Math.PI / 180);
    const port = res.ports.find((p) => p.name === c.in);
    return { ...c, mag, re: mag.map((m, i) => m * Math.cos(rad[i])), im: mag.map((m, i) => m * Math.sin(rad[i])), z0: port.wave ? null : port.impedance };
  });
  const views = [["db", "c.res.view.db"], ["phase", "c.res.view.phase"], ...(back.length ? [["vswr", "c.res.view.vswr"], ["smith", "c.res.view.smith"]] : [])];
  if (!views.some(([name]) => name === sView)) sView = "db";
  const freq = t("c.res.freq", { unit: fu.name }), body = node("div", {}), seg = node("div", { class: "seg" });
  const others = (S.state ? S.state.runs : []).filter((r) => r.run !== S.run && r.state === "done").map((r) => r.run);
  if (!others.includes(sOther)) sOther = "";
  const stored = (run) => otherRuns.get(`${S.project}/${run}`);
  /** The curves of the other run as series of this chart; value(c) gives the y values of one. */
  const under = (value, extra = {}) => {
    const o = sOther && stored(sOther);
    if (!o || !o.freq) return [];
    const ox = o.freq.map((f) => f / fu.scale);
    return o.s.flatMap((c) => {
      const y = value(c), mine = all.find((m) => m.out === c.out && m.in === c.in);
      return y ? [{ x: ox, y, color: mine ? mine.color : "--ink-2", name: `${label(c)} · ${sOther}`, dashed: true, ...extra }] : [];
    });
  };
  const draw = () => {
    seg.replaceChildren(...views.map(([name, key]) => {
      const b = node("button", { type: "button", class: name === sView ? "on" : "", text: t(key) });
      b.addEventListener("click", () => { sView = name; draw(); });
      return b;
    }));
    let plot, shown = all;
    if (sView === "db") {
      const floor = Math.max(-80, Math.floor(Math.min(...all.flatMap((c) => c.db), -30) / 10) * 10);
      plot = chart([...all.map((c) => ({ x, y: c.db, color: c.color, name: c.name })), ...under((c) => c.db)],
        freq, t("c.res.sdb"), [floor, 0], { x: fu.name, y: "dB" });
    } else if (sView === "phase") {
      plot = chart([...all.map((c) => ({ x, y: c.phase, color: c.color, name: c.name, wrap: 360 })), ...under((c) => c.phase, { wrap: 360 })],
        freq, t("c.res.phase"), [-180, 180], { x: fu.name, y: "°", yticks: [-180, -90, 0, 90, 180] });
    } else if (sView === "vswr") {
      shown = back;
      const ratio = back.map((c) => c.mag.map((m) => (m < 1 ? (1 + m) / (1 - m) : Infinity)));
      const top = Math.min(10, Math.max(2, Math.ceil(Math.max(...ratio.flat().filter(Number.isFinite), 1))));
      const swr = (c) => (c.out !== c.in ? null : c.db.map((v) => { const m = 10 ** (v / 20); return m < 1 ? Math.min((1 + m) / (1 - m), 1e6) : 1e6; }));
      plot = chart([...back.map((c, i) => ({ x, y: ratio[i].map((v) => Math.min(v, 1e6)), color: c.color, name: c.name })), ...under(swr)],
        freq, t("c.res.view.vswr"), [1, top], { x: fu.name, yticks: [1, ...ticks(1, top, 5).filter((v) => v > 1)] });
    } else {
      shown = back;
      plot = smith(back, x, fu.name);
    }
    body.replaceChildren(legend(shown.map((c) => [c.name, c.color])), plot.svg);
    if (sOther && stored(sOther) && sView !== "smith") body.append(node("p", { class: "note", text: t("c.res.compare.note", { run: sOther }) }));
  };
  draw();
  const fig = node("figure", {});
  const head = node("div", { class: "figure-head" }, node("b", { text: t(res.together ? "c.res.active" : "c.res.s") }), seg);
  if (others.length) {
    const pick = node("select", {}, node("option", { value: "", text: t("c.res.compare.none") }),
      ...others.map((r) => node("option", { value: r, text: r })));
    pick.value = sOther;
    const project = S.project;
    const load = async () => {
      if (sOther && !stored(sOther)) {
        const run = sOther, data = await api("GET", `api/projects/${project}/runs/${run}`);
        otherRuns.set(`${project}/${run}`, data.results || {});
      }
      draw();
    };
    pick.addEventListener("change", () => { sOther = pick.value; load().catch(() => { sOther = ""; pick.value = ""; draw(); }); });
    head.append(node("label", { class: "compare" }, t("c.res.compare"), pick));
    if (sOther && !stored(sOther)) load().catch(() => {});
  }
  fig.append(head, body);
  return fig;
}

function figure(title, body, lgd) {
  const fig = node("figure");
  fig.append(node("b", { text: title }));
  if (lgd) fig.append(lgd);
  fig.append(body);
  return fig;
}

/**
 * A polar plot of pattern cuts in dBi over the 30 dB below top. cuts: [{angle, dbi, color}],
 * angles in degrees. zero "top": the angle starts at the top and grows clockwise (cuts through
 * the z axis); zero "right": it starts at the right and grows counter-clockwise (the xy plane).
 */
function polar(cuts, zero, marks, top) {
  const W = 300, H = 300, cx = W / 2, cy = H / 2, R = 108;
  const floor = top - 30;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", class: "polar" });
  const dir = (deg) => (zero === "top" ? (deg - 90) : -deg) * Math.PI / 180;
  const at = (deg, r) => [cx + r * Math.cos(dir(deg)), cy + r * Math.sin(dir(deg))];
  for (let k = 1; k <= 3; k++) {
    svg.append(el("circle", { cx, cy, r: R * k / 3, fill: "none", style: "stroke:var(--grid)" }));
    svg.append(el("text", { x: cx + 3, y: cy - R * k / 3 + 12, "font-size": 10, style: "fill:var(--muted)" }, String(floor + 10 * k)));
  }
  for (let deg = 0; deg < 360; deg += 30) {
    const [x, y] = at(deg, R);
    svg.append(el("line", { x1: cx, y1: cy, x2: x, y2: y, style: "stroke:var(--grid)" }));
  }
  for (const [deg, label] of marks) {
    const [x, y] = at(deg, R + 15);
    svg.append(el("text", { x, y: y + 4, "text-anchor": "middle", "font-size": 11, style: "fill:var(--ink-2)" }, label));
  }
  for (const c of cuts) {
    const pts = c.angle.map((deg, i) => at(deg, R * Math.min(1, Math.max(0, (c.dbi[i] - floor) / 30))));
    svg.append(el("polygon", {
      points: pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" "), fill: "none",
      style: `stroke:var(${c.color})`, "stroke-width": 2, "stroke-linejoin": "round",
    }));
  }
  return svg;
}

/** Metres per unit of length of a description. */
const METRE = { nm: 1e-9, um: 1e-6, mm: 1e-3, cm: 1e-2, m: 1, mil: 2.54e-5, in: 2.54e-2 };

/** The pattern of one far-field monitor: two polar plots and the numbers of one frequency. */
function farField(ff, unit) {
  const fu = freqUnit(Math.max(...ff.summary.map((r) => r.frequency_hz)));
  const pick = node("select", {}, ...ff.summary.map((r, k) => node("option", { value: k, text: `${num(r.frequency_hz / fu.scale, 5)} ${fu.name}` })));
  const body = node("div", {});
  const db = (v) => (Number.isFinite(v) ? `${num(v, 3)} dBi` : "-");
  // all directions in three dimensions, when the server sends them: made once, so that turning
  // it survives a change of the frequency
  let ball = null, ballFigure = null;
  if (ff.sphere) {
    const canvas = node("canvas", { class: "pattern3d" }), read = node("div", { class: "readout" });
    const tell = (at) => read.replaceChildren(...(at ? [
      node("span", { class: "at", text: `θ ${num(at.theta, 3)}°, φ ${num(at.phi, 3)}°` }), node("span", { text: db(at.dbi) })]
      : [node("span", { text: t("c.res.far.3d.help") })]));
    ball = new Pattern3D(canvas, { css, onHover: tell });
    tell(null);
    ballFigure = figure(t("c.res.far.3d"), node("div", {}, canvas, read));
  }
  const draw = () => {
    const k = +pick.value, r = ff.summary[k];
    const cut = (plane, color) => ({ angle: ff.cuts[plane].angle_deg, dbi: ff.cuts[plane].dbi[k], color });
    // one scale for both plots: the rings mean the same level left and right
    const top = Math.ceil(Math.max(...["xz", "yz", "xy"].flatMap((p) => ff.cuts[p].dbi[k])) / 5) * 5;
    const plots = node("div", { class: "polars" },
      figure(t("c.res.far.elev"), polar([cut("xz", "--s1"), cut("yz", "--s2")], "top",
        [[0, "+z"], [90, "+x, +y"], [180, "-z"], [-90, "-x, -y"]], top), legend([[t("c.res.far.xz"), "--s1"], [t("c.res.far.yz"), "--s2"]])),
      figure(t("c.res.far.horizon"), polar([cut("xy", "--s3")], "right",
        [[0, "+x"], [90, "+y"], [180, "-x"], [270, "-y"]], top), legend([[t("c.res.far.xy"), "--s3"]])));
    if (ball) { plots.append(ballFigure); ball.set(ff.sphere.theta_deg, ff.sphere.phi_deg, ff.sphere.dbi[k], top); }
    const bw = r.beamwidth_deg || {};
    const widths = ["xz", "yz", "xy"].filter((p) => bw[p] != null).map((p) => `${p} ${num(bw[p], 3)}°`).join(", ");
    const rows = [
      [t("c.res.far.d"), db(r.directivity_dbi)],
      [t("c.res.far.peak"), `θ ${num(r.peak_theta_deg, 3)}°, φ ${num(r.peak_phi_deg, 3)}°`],
      ...(r.gain_dbi != null ? [[t("c.res.far.g"), db(r.gain_dbi)], [t("c.res.far.eff"), `${num(100 * r.radiation_efficiency, 3)} %`]] : []),
      ...(r.realized_gain_dbi != null ? [[t("c.res.far.rg"), db(r.realized_gain_dbi)], [t("c.res.far.teff"), `${num(100 * r.total_efficiency, 3)} %`]] : []),
      [t("c.res.far.bw"), widths || "-"],
      ...(r.front_to_back_db != null ? [[t("c.res.far.fb"), `${num(r.front_to_back_db, 3)} dB`]] : []),
    ];
    if (r.cross_sections) {               // a scatterer in a plane wave: areas in place of the numbers of an antenna
      const c = r.cross_sections, per = METRE[unit] ** 2;
      const area = (m2) => `${num(m2 / per, 4)} ${unit}²` + (m2 > 0 ? ` (${num(10 * Math.log10(m2), 4)} dBsm)` : "");
      rows.splice(0, rows.length, [t("c.res.cs.back"), area(c.radar_back_m2)],
        ...(c.radar_forward_m2 != null ? [[t("c.res.cs.forward"), area(c.radar_forward_m2)]] : []),
        [t("c.res.cs.largest", { theta: num(c.radar_largest_theta_deg, 3), phi: num(c.radar_largest_phi_deg, 3) }), area(c.radar_largest_m2)],
        [t("c.res.cs.scattering"), area(c.scattering_m2)],
        ...(c.scattering_along_m2 != null ? ["low", "high", "along"].map((way) => [t(`c.res.cs.${way}`), area(c[`scattering_${way}_m2`])]) : []),
        ...(c.absorption_m2 != null ? [[t("c.res.cs.absorption"), area(c.absorption_m2)], [t("c.res.cs.extinction"), area(c.extinction_m2)]] : []),
        [t("c.res.far.d"), db(r.directivity_dbi)]);
    }
    const table = node("div", { class: "tablewrap" }, node("table", {}, node("tbody", {},
      ...rows.map(([a, b]) => node("tr", {}, node("td", { text: a }), node("td", { text: b }))))));
    body.replaceChildren(plots, table);
    const walls = ff.ground.filter(([, kind]) => kind !== "layers"), layers = ff.ground.filter(([, kind]) => kind === "layers");
    if (walls.length) {
      body.append(node("p", { class: "note", text: t("c.res.far.ground", { walls: walls.map(([a, kind]) => `${a} (${kind})`).join(", ") }) }));
    }
    if (layers.length) body.append(node("p", { class: "note", text: t("c.res.far.layers", { axis: layers[0][0] }) }));
  };
  pick.addEventListener("change", draw);
  draw();
  const fig = node("figure", {});
  fig.append(node("b", { text: t("c.res.far", { monitor: ff.monitor }) + ofRun(ff) }),
    node("div", { class: "controls" }, pick), body);
  return fig;
}

function percentile(values, q) {
  const s = [...values].filter(Number.isFinite).sort((a, b) => a - b);
  return s.length ? s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))] : 0;
}

/**
 * The field of one monitor on its plane: the magnitude as a map with its scale and axes, the
 * outlines of the objects over it, a choice of the frequency and of a linear or a dB scale, and
 * the value under the pointer.
 */
function fieldMap(fd, res) {
  const fu = freqUnit(Math.max(...fd.freq)), unit = res.unit || "", [na, nb] = fd.axes;
  const canvas = node("canvas", { class: "fieldmap" }), read = node("div", { class: "readout" });
  const pick = node("select", {}, ...fd.freq.map((f, k) => node("option", { value: k, text: `${num(f / fu.scale, 5)} ${fu.name}` })));
  const tell = (at) => read.replaceChildren(...(at ? [
    node("span", { class: "at", text: `${na} ${num(at.u, 5)}, ${nb} ${num(at.v, 5)}${unit ? " " + unit : ""}` }),
    node("span", { text: t("c.res.field.at", { part: num(at.level, 3), db: Number.isFinite(at.db) ? num(at.db, 3) : "-∞" }) })]
    : [node("span", { text: t("c.res.field.help") })]));
  const map = new FieldMap(canvas, { css, cutObject, captions: { linear: "|E| / max", db: "dB" }, onHover: tell });
  const seg = node("div", { class: "seg" });
  const scales = () => seg.replaceChildren(...[["linear", "c.res.field.linear"], ["db", "c.res.field.db"]].map(([name, key]) => {
    const b = node("button", { type: "button", class: name === map.scale ? "on" : "", text: t(key) });
    b.addEventListener("click", () => { map.scale = name; scales(); map.draw(); });
    return b;
  }));
  const controls = node("div", { class: "controls" }, pick, seg);
  if (res.objects && fd.normal) {                 // a result read by an older server has no outlines
    const box = node("input", { type: "checkbox" });
    box.checked = true;
    box.addEventListener("change", () => { map.outlines = box.checked; map.draw(); });
    controls.append(node("label", {}, box, t("c.res.field.outlines")));
  }
  const show = () => map.set(fd, +pick.value, res.objects || [], unit);
  pick.addEventListener("change", show);
  scales(); tell(null); show();
  const mode = /^mode (\d+)$/.exec(fd.monitor === "modes" ? fd.run : "");     // of a cross-section
  const fig = figure(mode ? t("c.res.modes.field", { n: mode[1], axes: fd.axes })
    : t("c.res.field", { monitor: fd.monitor, axes: fd.axes }) + ofRun(fd), node("div", {}, canvas, read));
  fig.insertBefore(controls, fig.lastChild);
  return fig;
}

function renderResults() {
  const runs = S.state ? S.state.runs : [];
  $("res-empty").classList.toggle("hide", runs.length > 0);
  $("res-body").classList.toggle("hide", runs.length === 0);
  const sel = $("run-select");
  sel.replaceChildren(...runs.map((r) => node("option", { value: r.run, text: `${r.run} · ${t("c.state." + (r.state || "queued"))}` })));
  if (S.run) sel.value = S.run;
  const out = $("res-out"), status = $("res-status");
  out.replaceChildren();
  status.classList.remove("bad");
  const d = S.runData;
  if (!d) { status.textContent = ""; return; }
  const stt = d.status;
  if (stt.state === "queued") status.textContent = t("c.run.queued");
  else if (stt.state === "running") {
    const s = Math.max(0, Math.round(Date.now() / 1000 - stt.started));
    status.textContent = stt.step
      ? t("c.run.steps", { phase: stt.phase || "", step: stt.step.toLocaleString(), steps: stt.steps.toLocaleString(), s })
      : t("c.run.running", { phase: stt.phase || "", s });
  }
  else if (stt.state === "error") { status.textContent = t("c.run.error", { error: stt.error }); status.classList.add("bad"); }
  else status.textContent = t((stt.time_steps !== 0 ? "c.run.done" : d.results && d.results.modes ? "c.run.done.modes" : "c.run.done.fem") + (stt.where === "node" ? ".node" : ""), { cells: (stt.cells || 0).toLocaleString(), steps: (stt.time_steps || 0).toLocaleString(), s: stt.seconds });
  if (stt.state !== "done" || !d.results) return;

  const res = d.results, plots = node("div", { class: "plots" });
  if (res.left) out.append(node("p", { class: "note bad", text: t("c.res.left", { part: num(100 * res.left, 2) }) }));
  if (res.freq || res.flux.length || (res.diffraction || []).length) out.append(node("p", { class: "note", text: t("c.res.chart.help") }));
  if (res.freq) {
    const fu = freqUnit(Math.max(...res.freq)), x = res.freq.map((f) => f / fu.scale), colors = ["--s1", "--s2", "--s3", "--s4"];
    const sFig = sFigure(res, x, fu);
    plots.append(sFig);
    // the run ended before the structure had rung down: say by how much the curves may be off, and where
    const caution = (fig, v) => {
      if (v.truncation > 1e-2) {
        fig.append(node("figcaption", { class: "bad",
          text: t(v.sure ? "c.res.tail.low" : v.decayed ? "c.res.tail.shutoff" : "c.res.tail",
            { err: num(v.truncation, 2), f: v.sure ? hertz(v.sure) : "",
              low: v.lower ? hertz(v.lower[0]) : "", ns: v.lower ? num(1e9 * v.lower[1], 2) : "" }) }));
      }
    };

    for (const name of Object.keys(res.z_in)) {
      const z = res.z_in[name], span = [...z.re, ...z.im];
      const lim = [Math.min(percentile(span, 0.03), -10), Math.max(percentile(span, 0.97), 10)];
      const pad = 0.15 * (lim[1] - lim[0]);
      const zChart = chart([{ x, y: z.re, color: "--s1", name: t("c.res.re") }, { x, y: z.im, color: "--s2", name: t("c.res.im") }],
        t("c.res.freq", { unit: fu.name }), t("c.res.ohm"), [lim[0] - pad, lim[1] + pad], { x: fu.name, y: "Ω" });
      plots.append(figure(t(res.together ? "c.res.z.active" : "c.res.z", { port: name }), zChart.svg, legend([[t("c.res.re"), "--s1"], [t("c.res.im"), "--s2"]])));
    }
    for (const name of Object.keys(res.voltage)) {             // one record for each run
      const v = res.voltage[name];
      if (!v.t) { caution(sFig, v); continue; }               // a wave port has no voltage
      const tt = v.t.map((s) => s * 1e9), lumped = res.ports.filter((p) => !p.wave);
      const vChart = chart(v.v.map((row, i) => ({ x: tt, y: row, color: colors[i % 4], name: lumped[i] ? lumped[i].name : "" })),
        t("c.res.ns"), t("c.res.volt"), undefined, { x: "ns", y: "V" });
      const fig = figure(t(res.together ? "c.res.v.together" : "c.res.v", { port: name }), vChart.svg, legend(lumped.map((p, i) => [p.name, colors[i % 4]])));
      caution(fig, v);
      plots.append(fig);
    }
    out.append(plots);

    const rows = [];
    for (const name of res.driven) for (const dip of res.resonances[name]) {
      rows.push(node("tr", {},
        node("td", { text: name }), node("td", { text: `${num(dip.frequency / fu.scale, 5)} ${fu.name}` }),
        node("td", { text: `${num(dip.level_db, 3)} dB` }),
        node("td", { text: dip.band_lo !== null && dip.band_hi !== null ? `${num(dip.band_lo / fu.scale, 5)} – ${num(dip.band_hi / fu.scale, 5)} ${fu.name}`
          : dip.band_lo !== null || dip.band_hi !== null ? t("c.res.open") : "-" }),
        node("td", { text: dip.bandwidth !== null ? `${num(dip.bandwidth / fu.scale, 3)} ${fu.name} (${num(100 * dip.fractional_bandwidth, 3)} %)` : "-" })));
    }
    out.append(node("h3", { text: t("c.res.dips") }));
    if (rows.length) {
      out.append(node("div", { class: "tablewrap" }, node("table", {},
        node("thead", {}, node("tr", {}, ...["c.res.th.port", "c.res.th.f", "c.res.th.s", "c.res.th.band", "c.res.th.bw"].map((k) => node("th", { text: t(k) })))),
        node("tbody", {}, ...rows))));
    } else out.append(node("p", { class: "note", text: t("c.res.nodips") }));
  }
  for (const ff of res.far_fields || []) out.append(farField(ff, res.unit));
  if (res.incidence) {
    const inc = res.incidence, fu = freqUnit(Math.max(...inc.freq)), last = inc.freq.length - 1;
    const at = (k) => ({ a: num(inc.angle[k], 4), f: num(inc.freq[k] / fu.scale, 5) });
    const lo = at(0), hi = at(last), others = [...AX].filter((a) => a !== inc.axis);
    const towards = typeof inc.towards === "number"
      ? t("c.res.azimuth", { deg: num(inc.towards, 4), first: others[0], second: others[1] }) : inc.towards;
    out.append(node("p", { class: "note", text: last > 0
      ? t("c.res.incidence", { axis: inc.axis, towards, a0: lo.a, f0: lo.f, a1: hi.a, f1: hi.f, unit: fu.name })
      : t("c.res.incidence.one", { axis: inc.axis, towards, a0: lo.a, f0: lo.f, unit: fu.name }) }));
  }
  for (const dd of res.diffraction || []) out.append(orders(dd));
  if (res.rings) out.append(rings(res.rings));
  if (res.modes) out.append(guided(res.modes));
  for (const fl of res.flux) {
    const fu = freqUnit(Math.max(...fl.freq));
    const c = chart([{ x: fl.freq.map((f) => f / fu.scale), y: fl.value, color: "--s1" }], t("c.res.freq", { unit: fu.name }), t("c.res.flux"),
      undefined, { x: fu.name, y: "W" });
    out.append(figure(fl.monitor + ofRun(fl), c.svg));
  }
  for (const fd of res.fields) out.append(fieldMap(fd, res));
  if (res.files.length) {
    const p = node("p", { class: "note", text: t("c.res.files") + " " });
    res.files.forEach((name, i) => {
      if (i) p.append(", ");
      p.append(node("a", { href: `api/projects/${S.project}/runs/${S.run}/files/${encodeURIComponent(name)}`, text: name }));
    });
    out.append(p);
  }
}

/**
 * The diffraction orders of one monitor: the power of the strongest ones over the frequency, and a
 * table of every order that travels with its angle from the axis of the monitor.
 */
function orders(dd) {
  const fu = freqUnit(Math.max(...dd.freq)), x = dd.freq.map((f) => f / fu.scale), colors = ["--s1", "--s2", "--s3", "--s4"];
  const share = t(dd.share_of === "port" ? "c.res.share.port" : "c.res.share.wave");
  const rows = dd.orders.map((o, i) => ({ o, power: dd.power[i], angle: dd.angle[i], right: dd.right ? dd.right[i] : null, top: Math.max(...dd.power[i]) }))
    .sort((p, q) => q.top - p.top);
  const box = node("div", {});
  if (x.length > 1) {
    const shown = rows.slice(0, 8);
    const c = chart(shown.map((r, i) => ({ x, y: r.power, color: colors[i % 4], dashed: i >= 4, name: `(${r.o.join(", ")})` })),
      t("c.res.freq", { unit: fu.name }), share, undefined, { x: fu.name });
    box.append(c.svg);
  }
  const range = (values, digits, unit) => {
    const v = values.filter((y) => y !== null && Number.isFinite(y));
    if (!v.length) return "-";
    const lo = v[0], hi = v[v.length - 1];
    return lo === hi ? `${num(lo, digits)}${unit}` : `${num(lo, digits)}${unit} → ${num(hi, digits)}${unit}`;
  };
  const travels = (r) => x.filter((_, k) => r.angle[k] !== null);
  box.append(node("div", { class: "tablewrap" }, node("table", {},
    node("thead", {}, node("tr", {}, ...[t("c.res.order", { axes: dd.axes.split("").join(", ") }), t("c.res.order.f", { unit: fu.name }), t("c.res.order.angle"), share, ...(dd.right ? [t("c.res.order.right"), t("c.res.order.left")] : [])].map((text) => node("th", { text })))),
    node("tbody", {}, ...rows.slice(0, 40).map((r) => node("tr", {},
      node("td", { text: `(${r.o[0]}, ${r.o[1]})` }), node("td", { text: range(travels(r), 5, "") }),
      node("td", { text: range(r.angle, 4, "°") }),
      ...[r.power, ...(r.right ? [r.right, r.power.map((p, k) => p - r.right[k])] : [])].map((v) =>
        node("td", { text: range(v.filter((_, k) => r.angle[k] !== null), 4, "") }))))))));
  const lgd = x.length > 1 ? legend(rows.slice(0, 8).map((r, i) => [`(${r.o[0]}, ${r.o[1]})`, colors[i % 4]])) : null;
  return figure(t("c.res.orders", { monitor: dd.monitor }) + ofRun(dd), box, lgd);
}

/** What rang in the structure: a table of the resonances. */
function rings(list) {
  if (!list.length) return figure(t("c.res.rings"), node("p", { class: "note", text: t("c.res.rings.none") }));
  const fu = freqUnit(Math.max(...list.map((r) => r.frequency_hz)));
  const heads = [t("c.res.freq", { unit: fu.name }), t("c.res.rings.q"), t("c.res.rings.strength")];
  return figure(t("c.res.rings"), node("div", { class: "tablewrap" }, node("table", {},
    node("thead", {}, node("tr", {}, ...heads.map((text) => node("th", { text })))),
    node("tbody", {}, ...list.map((r) => node("tr", {},
      node("td", { text: num(r.frequency_hz / fu.scale, 6) + (r.sure ? "" : " ?") }),
      node("td", { text: r.quality_factor === null ? t("c.res.rings.lossless") : num(r.quality_factor, 4) }),
      node("td", { text: num(r.strength, 2) })))))),
  list.every((r) => r.sure) ? null : node("p", { class: "note", text: t("c.res.rings.unsure") }));
}

/** The modes of a cross-section: their numbers at the middle of the band, and the indices over it. */
function guided(found) {
  const k = Math.floor(found.freq.length / 2), fu = freqUnit(Math.max(...found.freq));
  const share = `share_of_e_along_${found.axes[0]}`, line = found.modes.some((m) => m.impedance_ohm);
  const heads = [t("c.res.modes.mode"), t("c.res.modes.index"), t("c.res.modes.group"), t("c.res.modes.loss"),
    t("c.res.modes.share", { axis: found.axes[0] }), t("c.res.modes.area", { unit: `${found.unit}²` }),
    ...(line ? [t("c.res.modes.impedance")] : [])];
  const cell = (v, digits) => node("td", { text: v === null || v === undefined ? "–" : num(v, digits) });
  const table = node("div", { class: "tablewrap" }, node("table", {},
    node("thead", {}, node("tr", {}, ...heads.map((text) => node("th", { text })))),
    node("tbody", {}, ...found.modes.map((m, i) => node("tr", {},
      node("td", { text: String(i) }), cell(m.index[k], 6), cell(m.group_index[k], 5), cell(m.loss_db_per_m[k], 3),
      cell(m[share][k], 2), cell(m.area[k], 4), ...(line ? [cell(m.impedance_ohm && m.impedance_ohm[k], 4)] : []))))));
  const title = t("c.res.modes", { f: num(found.freq[k] / fu.scale, 5), unit: fu.name });
  const ends = found.modes.map((m) => [Math.min(...m.index), Math.max(...m.index)]);
  if (ends.every(([low, high]) => high - low < 1e-3 * high)) return figure(title, table);      // a flat line
  const colors = ["--s1", "--s2", "--s3", "--s4"], x = found.freq.map((f) => f / fu.scale);
  const c = chart(found.modes.map((m, i) => ({ x, y: m.index, color: colors[i % 4] })),
    t("c.res.freq", { unit: fu.name }), t("c.res.modes.index"), undefined, { x: fu.name });
  return figure(title, node("div", {}, table, c.svg),
    legend(found.modes.slice(0, 8).map((_, i) => [String(i), colors[i % 4]])));
}

const isLive = () => !!S.runData && ["queued", "running"].includes(S.runData.status.state);

/** The run button and the short status beside it: what a live run is doing, or why one did not start. */
function syncRun(message, bad = false) {
  const status = $("run-status");
  $("run").disabled = isLive() || !(S.state && S.state.preview);
  $("run-stop").classList.toggle("hide", !isLive());
  $("run-stop").disabled = false;
  status.classList.toggle("bad", bad);
  status.textContent = message !== undefined ? message : isLive() ? $("res-status").textContent : "";
}

/** Show one run and, while it is waiting or running, ask again every second. An answer that
 *  arrives after the user has moved on to another run or project is dropped. */
async function openRun(run) {
  const token = ++S.token, project = S.project;
  clearTimeout(S.poll);
  const data = run ? await api("GET", `api/projects/${project}/runs/${run}`) : null;
  if (token !== S.token) return;
  S.run = run; S.runData = data;
  renderResults();
  renderChat();
  followChat();
  syncRun();
  if (!isLive()) return;
  S.poll = setTimeout(async () => {
    if (token !== S.token) return;
    await openRun(run);
    if (S.run === run && S.project === project && !isLive()) {        // it has just ended
      const state = await api("GET", `api/projects/${project}`);
      if (S.project !== project) return;
      S.state = state;
      renderResults();
      if (S.runData.status.state === "done") { S.chat = "results"; renderChat(); }
    }
  }, 1000);
}

$("run").addEventListener("click", async () => {
  syncRun(t("c.run.sent"));
  $("run").disabled = true;
  try {
    const out = await api("POST", `api/projects/${S.project}/runs`, {});
    S.state = out;
    setWork("results");
    await openRun(out.run);
  } catch (e) { syncRun(e.message, true); }
});
$("run-select").addEventListener("change", () => openRun($("run-select").value));
$("run-stop").addEventListener("click", async () => {
  $("run-stop").disabled = true;                 // the run ends at its next progress report
  try { await api("POST", `api/projects/${S.project}/runs/${S.run}/stop`, {}); } catch (e) { syncRun(e.message, true); }
});

// ---------------------------------------------------------------------------------------------
// Tabs, projects, start
// ---------------------------------------------------------------------------------------------
function setWork(name) {
  S.work = name;
  document.querySelectorAll("#work-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.w === name));
  for (const w of ["mesh", "json", "results"]) $("w-" + w).classList.toggle("hide", w !== name);
  if (name === "mesh") viewer.draw();
}
document.querySelectorAll("#work-tabs button").forEach((b) => b.addEventListener("click", () => setWork(b.dataset.w)));

/** While a project is being read and meshed, which takes a few seconds for a large one. */
function loading(on) {
  document.querySelector(".studio").classList.toggle("busy", on);
  $("run").disabled = true;
  $("run-status").classList.remove("bad");
  $("run-status").textContent = on ? t("c.mesh.loading") : "";
}

function renderWork(fresh) {
  renderMesh(fresh);
  renderJson();
  renderResults();
  syncRun();
}

let projects = [];
function renderProjects() {
  const sel = $("project");
  if (S.state && S.state.project.id === S.project) {
    const i = projects.findIndex((p) => p.id === S.project);
    if (i >= 0) projects[i] = S.state.project;
  }
  sel.replaceChildren(...projects.map((p) => node("option", { value: p.id, text: p.title })));
  if (S.project) sel.value = S.project;
}

/** Show a project. Its mesh can take seconds to arrive; an answer that comes after the user has
 *  opened another project is dropped. */
async function openProject(id) {
  clearTimeout(S.poll);
  const token = ++S.token;
  S.project = id;
  S.run = null; S.runData = null; S.chat = "setup";
  $("project").value = id;
  loading(true);
  let state;
  try { state = await api("GET", `api/projects/${id}`); } finally { if (token === S.token) loading(false); }
  if (token !== S.token) return;
  S.state = state;
  history.replaceState(null, "", "#" + id);
  $("chat-note").textContent = "";
  viewer.plane = "xy";
  renderProjects();
  renderWork("new");
  await openRun(S.state.runs.length ? S.state.runs[0].run : null);
  setWork(S.work);
}

async function newProject() {
  const out = await api("POST", "api/projects", { title: t("c.untitled") });
  projects.unshift(out.project);
  await openProject(out.project.id);
}

$("project").addEventListener("change", () => openProject($("project").value));
$("new").addEventListener("click", newProject);
let armed = 0;
$("delete").addEventListener("click", async () => {
  const b = $("delete");
  if (Date.now() - armed > 4000) {          // the first press asks, a second one within four seconds deletes
    armed = Date.now(); b.textContent = t("c.delete.sure");
    setTimeout(() => { b.textContent = t("c.delete"); }, 4000);
    return;
  }
  armed = 0; b.textContent = t("c.delete");
  await api("POST", `api/projects/${S.project}/delete`, {});
  projects = projects.filter((p) => p.id !== S.project);
  if (projects.length) await openProject(projects[0].id); else await newProject();
});

// An invitation in the address (#token=...) was for the sign-in: it is not the name of a
// project, and it does not stay in the address.
function dropInvitation() {
  if (location.hash.startsWith("#token=")) {
    history.replaceState(null, "", location.pathname + location.search);
  }
}
window.addEventListener("hashchange", dropInvitation);

if (local) {
  const info = await api("GET", "api/studio");
  S.model = info.model; S.info = info;
  const pill = $("model-pill");
  pill.textContent = info.model ? t("c.model.on", { model: info.model }) : t("c.model.off");
  pill.classList.toggle("on", !!info.model);
  pill.title = t("c.model.data", { path: info.data });
  if (!info.model) $("chat-note").textContent = t("c.model.how");
  if (info.nodes) {                          // the larger runs go to a compute node
    const run = $("run");
    run.dataset.i18n = "c.run.go.nodes";
    run.textContent = t("c.run.go.nodes");
    run.title = t("c.run.nodes.tip", { cells: info.nodes.max_cells.toLocaleString() });
    const lead = document.querySelector('[data-i18n="c.lead"]');
    lead.dataset.i18n = "c.lead.nodes";
    lead.textContent = t("c.lead.nodes");
  }
  projects = (await api("GET", "api/projects")).projects;
  renderProjects();                          // the list shows while the first project is meshed
  dropInvitation();
  const wanted = location.hash.slice(1);
  if (projects.some((p) => p.id === wanted)) await openProject(wanted);
  else if (projects.length) await openProject(projects[0].id);
  else await newProject();
}
