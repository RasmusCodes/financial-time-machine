// Entry point: loads the shared data, builds the accessible tab bar, keeps state in the URL hash,
// handles theme switching and the embedded (iframe) mode.
import { h, clear, readHash, writeHash, getJSON, getText, parseCSV, num } from "./lib/util.js";
import { redrawAll, refreshVisible } from "./lib/charts.js";
import * as overview from "./views/overview.js";
import * as monitor from "./views/monitor.js";
import * as lab from "./views/lab.js";
import * as stream from "./views/stream.js";
import * as experiments from "./views/experiments.js";
import * as math from "./views/math.js";
import * as dataView from "./views/data.js";

const TABS = [["overview", "Overview", overview], ["monitor", "Monitor", monitor], ["lab", "Detector lab", lab],
  ["stream", "Streaming demo", stream], ["experiments", "Experiments", experiments], ["math", "Mathematics", math], ["data", "Data & API", dataView]];
const root = document.documentElement;
const embed = root.classList.contains("embed");
const tabsEl = document.getElementById("tabs"), panelsEl = document.getElementById("panels"), appEl = document.getElementById("app");
const state = { active: null, mounted: new Map(), params: {}, ctx: null };

function buildTabs() {
  clear(tabsEl, TABS.map(([id, label]) => h("button", { type: "button", role: "tab", id: "tab-" + id, "aria-controls": "panel-" + id,
    "aria-selected": "false", tabindex: "-1", onclick: () => go(id) }, label)));
  tabsEl.addEventListener("keydown", (ev) => {
    const btns = [...tabsEl.querySelectorAll('[role="tab"]')], i = btns.indexOf(document.activeElement);
    if (i < 0) return;
    const j = { ArrowRight: (i + 1) % btns.length, ArrowLeft: (i - 1 + btns.length) % btns.length, Home: 0, End: btns.length - 1 }[ev.key];
    if (j === undefined) return;
    ev.preventDefault();
    btns[j].focus();
    go(TABS[j][0]);
  });
  clear(panelsEl, TABS.map(([id]) => h("section", { role: "tabpanel", id: "panel-" + id, "aria-labelledby": "tab-" + id, class: "panel", hidden: true })));
}

function go(tab, params) {
  if (params) state.params[tab] = params;
  writeHash({ tab, ...(state.params[tab] || {}) }, true);
  route();
}
function setParams(tab, params) {
  state.params[tab] = params;
  if (state.active === tab) writeHash({ tab, ...params });
}

async function route() {
  const p = readHash();
  const tab = TABS.some((t) => t[0] === p.tab) ? p.tab : "overview";
  delete p.tab;
  state.params[tab] = p;
  const prev = state.active;
  state.active = tab;
  for (const [id] of TABS) {
    const sel = id === tab, btn = document.getElementById("tab-" + id);
    btn.setAttribute("aria-selected", String(sel));
    btn.tabIndex = sel ? 0 : -1;
    document.getElementById("panel-" + id).hidden = !sel;
  }
  if (prev && prev !== tab) TABS.find((t) => t[0] === prev)[2].hide?.();
  const mod = TABS.find((t) => t[0] === tab)[2], panel = document.getElementById("panel-" + tab);
  try {
    if (!state.mounted.has(tab)) {
      panel.replaceChildren(h("p", { class: "loading" }, "Loading…"));
      state.mounted.set(tab, Promise.resolve(mod.mount(panel, state.ctx)));
    }
    await state.mounted.get(tab);
    if (state.active !== tab) return;
    await mod.update?.(p);
    mod.show?.();
  } catch (err) {
    console.error(err);
    panel.replaceChildren(h("div", { class: "error" }, `This view could not be rendered: ${err.message || err}`));
  }
  refreshVisible(panel);
  postHeight();
}

// ------------------------------------------------------------------ theme
function currentTheme() { return root.getAttribute("data-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); }
function applyTheme(t, persist) {
  if (t === "dark" || t === "light") root.setAttribute("data-theme", t); else root.removeAttribute("data-theme");
  if (persist) { try { localStorage.setItem("theme", t); } catch (e) { /* storage blocked */ } }
  redrawAll();
  for (const [, , mod] of TABS) mod.onTheme?.();
}
document.getElementById("theme-toggle").addEventListener("click", () => applyTheme(currentTheme() === "dark" ? "light" : "dark", true));
matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => { if (!root.getAttribute("data-theme")) applyTheme(null, false); });

// ------------------------------------------------------------------ embed: height to the parent, theme from the parent
let lastHeight = 0;
function postHeight() {
  if (!embed || window.parent === window) return;
  const height = Math.ceil(appEl.getBoundingClientRect().height);
  if (Math.abs(height - lastHeight) < 2) return;
  lastHeight = height;
  window.parent.postMessage({ type: "ftm-height", height }, "*");
}
if (embed) {
  if ("ResizeObserver" in window) new ResizeObserver(postHeight).observe(appEl);
  window.addEventListener("load", postHeight);
}
window.addEventListener("message", (ev) => {
  if (ev.origin !== location.origin) return;
  const d = ev.data;
  if (d && d.type === "theme" && (d.theme === "dark" || d.theme === "light" || d.theme == null)) applyTheme(d.theme, false);
});

// ------------------------------------------------------------------ boot
async function boot() {
  buildTabs();
  if (!window.FTM) throw new Error("the browser engine (js/ftm-engine.js) did not load");
  const [meta, index, exps] = await Promise.all([getJSON("meta.json"), getJSON("monitor/index.json"),
    getJSON("experiments.json").catch(() => [])]);
  const alerts = getText("monitor/alerts.csv").then((txt) => {
    const rows = parseCSV(txt), cols = rows.shift() || [];
    return rows.map((r) => Object.fromEntries(cols.map((c, i) => [c, r[i]])));
  }).catch(() => null);
  state.ctx = { meta, index, experiments: Array.isArray(exps) ? exps : (exps.experiments || []), alerts, go, setParams, postHeight, embed };
  document.getElementById("runinfo").textContent = [index.run_id, meta.model_version, `${num(index.n_series ?? index.series.length)} series`].filter(Boolean).join(" · ");
  window.addEventListener("hashchange", route);
  window.addEventListener("popstate", route);
  await route();
}
boot().catch((err) => {
  console.error(err);
  panelsEl.replaceChildren(h("div", { class: "error" }, `The terminal could not start: ${err.message || err}. Serve the web/ folder over HTTP (for example python -m http.server) rather than opening the file directly.`));
});
