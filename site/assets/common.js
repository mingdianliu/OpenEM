// SPDX-License-Identifier: GPL-3.0-or-later
// Shared header, footer and translation. Text in the HTML is the English fallback; an element with
// data-i18n="key" gets its text from the active language file, data-i18n-html="key" its markup
// (only ever from our own JSON files), data-i18n-attr="attr:key;attr:key" its attributes.
(function () {
  const PAGES = [
    ["index.html", "nav.home"], ["learn.html", "nav.learn"], ["results.html", "nav.results"],
    ["scaling.html", "nav.scaling"], ["build.html", "nav.build"], ["chat.html", "nav.chat"],
  ];
  const REPO = "https://github.com/mingdianliu/OpenEM";
  const STORE = "openem.lang";

  function pickLang() {
    const q = new URLSearchParams(location.search).get("lang");
    if (q === "en" || q === "zh-CN") return q;
    try {
      const s = localStorage.getItem(STORE);
      if (s === "en" || s === "zh-CN") return s;
    } catch (e) { /* storage blocked */ }
    return (navigator.language || "").toLowerCase().startsWith("zh") ? "zh-CN" : "en";
  }

  const lang = pickLang();
  let dict = {};
  let names = { en: "English", "zh-CN": "Chinese" };

  function t(key, vars) {
    let s = Object.prototype.hasOwnProperty.call(dict, key) ? dict[key] : key;
    if (vars) for (const k of Object.keys(vars)) s = s.split("{" + k + "}").join(String(vars[k]));
    return s;
  }

  function apply(root) {
    (root || document).querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.getAttribute("data-i18n");
      if (k in dict) el.textContent = dict[k];
    });
    (root || document).querySelectorAll("[data-i18n-html]").forEach((el) => {
      const k = el.getAttribute("data-i18n-html");
      if (k in dict) el.innerHTML = dict[k];
    });
    (root || document).querySelectorAll("[data-i18n-attr]").forEach((el) => {
      for (const pair of el.getAttribute("data-i18n-attr").split(";")) {
        const [attr, k] = pair.split(":");
        if (attr && k && k in dict) el.setAttribute(attr.trim(), dict[k.trim()]);
      }
    });
  }

  function header() {
    const here = location.pathname.split("/").pop() || "index.html";
    const h = document.createElement("header");
    h.className = "site-header";
    const links = PAGES.map(([href, key]) =>
      `<a href="${href}" data-i18n="${key}"${href === here ? ' class="active"' : ""}>${href.replace(".html", "")}</a>`
    ).join("");
    const other = lang === "en" ? "zh-CN" : "en";
    h.innerHTML = `<div class="wrap">
        <a class="brand" href="index.html">Open<span>EM</span></a>
        <nav class="nav">${links}</nav>
        <div class="header-tools">
          <button class="btn" id="lang-toggle" type="button" lang="${other}">${names[other]}</button>
          <a class="btn" href="${REPO}" rel="noopener">GitHub</a>
        </div></div>`;
    document.body.prepend(h);
    h.querySelector("#lang-toggle").addEventListener("click", () => {
      try { localStorage.setItem(STORE, other); } catch (e) { /* storage blocked */ }
      const u = new URL(location.href);
      if (u.searchParams.has("lang")) { u.searchParams.delete("lang"); location.href = u.toString(); }
      else location.reload();        // an address with a #part would not load again when set anew
    });
  }

  function footer() {
    const f = document.createElement("footer");
    f.className = "site-footer";
    f.innerHTML = `<div class="wrap"><p data-i18n-html="footer.text">OpenEM is released under GPL-3.0-or-later.
      Tidy3D is a product of Flexcompute; OpenEM is an independent project and is not affiliated with it.</p>
      <p><a href="${REPO}">${REPO.replace("https://", "")}</a></p></div>`;
    document.body.append(f);
  }

  async function load(path) {
    const r = await fetch(path);
    if (!r.ok) throw new Error(path + " " + r.status);
    return r.json();
  }

  const ready = (async () => {
    try { names = await load("i18n/languages.json"); } catch (e) { /* keep defaults */ }
    let en = {};
    try { en = await load("i18n/en.json"); } catch (e) { /* fallback text stays */ }
    let loc = {};
    if (lang !== "en") {
      try { loc = await load(`i18n/${lang}.json`); } catch (e) { /* fall back to English */ }
    }
    dict = Object.assign({}, en, loc);
    document.documentElement.lang = lang;
    if (document.readyState === "loading") await new Promise((r) => addEventListener("DOMContentLoaded", r));
    header();
    footer();
    apply(document);
    if (dict["page.title." + (document.body.dataset.page || "")]) {
      document.title = dict["page.title." + document.body.dataset.page];
    }
  })();

  window.OE = { t, apply, ready, lang, REPO, load };
})();
