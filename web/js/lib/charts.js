// Plotly wrapper: every chart is a spec function of the current theme, so a theme switch redraws it in place.
const registry = new Set();
const MONO = 'ui-monospace, "Cascadia Mono", "SF Mono", Menlo, Consolas, monospace';
const SANS = 'system-ui, -apple-system, "Segoe UI", sans-serif';

export function theme() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  return {
    ink: v("--ink"), ink2: v("--ink-2"), muted: v("--muted"), rule: v("--rule"), ruleStrong: v("--rule-strong"), grid: v("--grid"),
    axis: v("--axis"), surface: v("--surface"), surface2: v("--surface-2"), accent: v("--accent"),
    s: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => v(`--s${i}`)), q: [0, 1, 2, 3, 4, 5].map((i) => v(`--q${i}`)),
    online: v("--accent"), hind: v("--s7"), replay: v("--s2"), alarm: v("--s8"),
    label: { economically_meaningful: v("--s1"), statistical_anomaly: v("--s4"), pending: v("--muted") },
    dark: cs.getPropertyValue("color-scheme").trim() === "dark",
  };
}
export const alpha = (hex, a) => {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex || "");
  if (!m) return hex;
  const n = parseInt(m[1], 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
};
export const seqScale = (t) => [[0, t.q[0]], [0.03, t.q[1]], [0.12, t.q[2]], [0.35, t.q[3]], [0.7, t.q[4]], [1, t.q[5]]];

function axis(t, extra) {
  return Object.assign({ gridcolor: t.grid, linecolor: t.axis, zerolinecolor: t.axis, tickcolor: t.axis, showline: true,
    tickfont: { family: MONO, size: 10, color: t.muted }, title: { font: { size: 11, color: t.muted } }, automargin: true }, extra);
}
function merge(a, b) {
  if (!b) return a;
  for (const [k, v] of Object.entries(b)) {
    if (v && typeof v === "object" && !Array.isArray(v) && a[k] && typeof a[k] === "object" && !Array.isArray(a[k])) a[k] = merge({ ...a[k] }, v);
    else a[k] = v;
  }
  return a;
}
export function layout(t, extra = {}) {
  const base = {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: SANS, size: 11, color: t.muted }, margin: { l: 50, r: 12, t: 28, b: 30 },
    showlegend: true, legend: { orientation: "h", x: 0, y: 1.0, yanchor: "bottom", font: { size: 10.5, color: t.ink2 }, bgcolor: "rgba(0,0,0,0)" },
    hoverlabel: { bgcolor: t.surface, bordercolor: t.ruleStrong, font: { color: t.ink, family: MONO, size: 11 } },
    hovermode: "closest", bargap: 0.15, dragmode: "zoom",
  };
  // axes: copy the default style onto every xaxis*/yaxis* key the spec mentions
  const out = merge(base, {});
  const keys = new Set(["xaxis", "yaxis", ...Object.keys(extra).filter((k) => /^[xy]axis\d*$/.test(k))]);
  for (const k of keys) out[k] = axis(t, extra[k]);
  for (const [k, v] of Object.entries(extra)) if (!keys.has(k)) out[k] = v && typeof v === "object" && !Array.isArray(v) && out[k] ? merge({ ...out[k] }, v) : v;
  return out;
}
const CONFIG = { displaylogo: false, responsive: true, displayModeBar: "hover",
  modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines", "hoverCompareCartesian", "hoverClosestCartesian"] };

let waiting = false;
function draw(el) {
  if (!window.Plotly) {        // Plotly loads asynchronously: draw once it arrives, so a slow CDN never blocks the page
    if (window.__plotlyFailed) { el.textContent = "Charts need Plotly from cdn.jsdelivr.net, which did not load."; el.classList.add("muted"); return; }
    el._stale = true;
    const s = document.getElementById("plotly-js");
    if (!waiting && s) { waiting = true; s.addEventListener("load", redrawAll); s.addEventListener("error", () => { window.__plotlyFailed = true; redrawAll(); }); }
    return;
  }
  if (!el.isConnected || el.offsetParent === null) {   // not in the page yet, or in a hidden tab: draw when shown
    el._stale = true;
    if (!el._retry) { el._retry = true; setTimeout(() => { el._retry = false; if (el._stale && el.isConnected && el.offsetParent !== null) draw(el); }, 0); }
    return;
  }
  el._stale = false;
  const t = theme();
  const spec = el._spec(t);
  const lay = layout(t, spec.layout || {});
  if (spec.height) lay.height = spec.height;
  const narrow = window.innerWidth < 640;      // touch screens: the hover mode bar would sit on the legend
  window.Plotly.react(el, spec.data, lay, Object.assign({}, CONFIG, narrow ? { displayModeBar: false } : {}, spec.config || {}));
}
/** chart(el, t => ({data, layout, height})) - draws now (or when the element becomes visible) and on theme changes. */
export function chart(el, specFn) {
  el._spec = specFn;
  registry.add(el);
  draw(el);
  return el;
}
export function redrawAll() {
  for (const el of [...registry]) {
    if (!el.isConnected) { registry.delete(el); try { window.Plotly && window.Plotly.purge(el); } catch (e) { /* already gone */ } continue; }
    draw(el);
  }
}
/** After a hidden container becomes visible: draw stale charts and resize the rest. */
export function refreshVisible(root) {
  for (const el of [...registry]) {
    if (!el.isConnected) { registry.delete(el); continue; }
    if (root && !root.contains(el)) continue;
    if (el._stale) draw(el);
    else if (window.Plotly && el.offsetParent !== null && el.data) { try { window.Plotly.Plots.resize(el); } catch (e) { /* not drawn yet */ } }
  }
}
// helpers for common marks
export const hline = (y, color, dash = "dash", yref = "y", xref = "paper") => ({ type: "line", xref, yref, x0: 0, x1: 1, y0: y, y1: y, line: { color, width: 1, dash } });
export const vline = (x, color, dash = "dot", width = 1, yref = "paper") => ({ type: "line", xref: "x", yref, x0: x, x1: x, y0: 0, y1: 1, line: { color, width, dash } });
export const note = (text, t, x = 0, y = 1, extra = {}) => Object.assign({ text, xref: "paper", yref: "paper", x, y, xanchor: "left", yanchor: "bottom", showarrow: false, font: { size: 10.5, color: t.muted } }, extra);
