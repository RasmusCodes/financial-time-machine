// Small DOM, formatting, data and URL helpers shared by every view.
export const DATA = new URL("../../data/", import.meta.url);
export const REPO = "https://github.com/RasmusCodes/financial-time-machine";
export const repoFile = (p) => `${REPO}/blob/main/${p}`;

export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, v);
  }
  for (const kid of kids.flat(Infinity)) if (kid != null && kid !== false) el.append(kid instanceof Node ? kid : String(kid));
  return el;
}
export const clear = (el, ...kids) => { el.replaceChildren(...kids.flat(Infinity).filter((k) => k != null && k !== false)); return el; };
export const link = (href, text) => h("a", { href, target: href.startsWith("http") ? "_blank" : null, rel: href.startsWith("http") ? "noopener" : null }, text);

// ------------------------------------------------------------------ numbers
const MINUS = "−";
export function num(v, sig = 4) {
  if (v == null || v === "" || (typeof v === "number" && !Number.isFinite(v))) return "–";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v !== "number") return String(v);
  if (v === 0) return "0";
  const a = Math.abs(v);
  let s;
  if (a >= 1e9 || a < 1e-4) s = v.toExponential(2);
  else if (a >= 10 ** sig) s = Math.round(v).toLocaleString("en-US");
  else s = String(+v.toPrecision(sig));
  return s.replace("-", MINUS);
}
export const fix = (v, d = 2) => (v == null || !Number.isFinite(+v) ? "–" : (+v).toFixed(d).replace("-", MINUS));
export const signed = (v, d = 2) => (v == null || !Number.isFinite(+v) ? "–" : (v > 0 ? "+" : "") + fix(v, d));
export const pval = (p) => (p == null || !Number.isFinite(+p) ? "–" : p < 0.001 ? "<0.001" : (+p).toFixed(3));
export const pct = (v, d = 1) => (v == null || !Number.isFinite(+v) ? "–" : (100 * v).toFixed(d) + "%");
export const big = (v) => (v == null || !Number.isFinite(+v) ? "–" : Math.round(v).toLocaleString("en-US"));
export function wilson(k, n, z = 1.6448536269514722) {   // 90% by default
  if (!(n > 0)) return [NaN, NaN];
  const p = k / n, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d, w = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
  return [Math.max(0, c - w), Math.min(1, c + w)];
}

// ------------------------------------------------------------------ data
// Every data request and download link goes through dataURL: paths stay relative to web/data/, and when the hosting
// site sets window.FTM_ASSET_VERSION the version is appended as ?v=... so a cached copy is never served stale.
export function dataURL(path) {
  const u = new URL(path, DATA), v = window.FTM_ASSET_VERSION;
  if (v) u.searchParams.set("v", v);
  return u.href;
}
const cache = new Map();
function fetchData(path, kind) {
  const key = kind + ":" + path;
  if (!cache.has(key)) {
    const p = fetch(dataURL(path)).then((r) => { if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`); return kind === "json" ? r.json() : r.text(); });
    p.catch(() => cache.delete(key));
    cache.set(key, p);
  }
  return cache.get(key);
}
export const getJSON = (path) => fetchData(path, "json");
export const getText = (path) => fetchData(path, "text");

export function parseCSV(text) {          // RFC 4180-ish: quotes, escaped quotes, CRLF
  const rows = []; let row = [], cell = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else q = false; } else cell += c; }
    else if (c === '"') q = true;
    else if (c === ",") { row.push(cell); cell = ""; }
    else if (c === "\n" || c === "\r") { if (c === "\r" && text[i + 1] === "\n") i++; row.push(cell); rows.push(row); row = []; cell = ""; }
    else cell += c;
  }
  if (cell !== "" || row.length) { row.push(cell); rows.push(row); }
  return rows.filter((r) => r.some((c) => c.trim() !== ""));
}
export function toCSV(columns, rows) {
  const esc = (v) => { if (v == null || (typeof v === "number" && !Number.isFinite(v))) return ""; const s = String(v); return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  return [columns.map(esc).join(","), ...rows.map((r) => r.map(esc).join(","))].join("\n") + "\n";
}
export function download(name, text, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = h("a", { href: url, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// ------------------------------------------------------------------ misc
export function debounce(fn, ms = 150) { let t = null; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
export function rafThrottle(fn) {        // requestAnimationFrame with a timer fallback (rAF pauses in hidden panes)
  let pending = false, args = null;
  return (...a) => {
    args = a; if (pending) return; pending = true;
    let done = false;
    const run = () => { if (done) return; done = true; pending = false; fn(...args); };
    requestAnimationFrame(run); setTimeout(run, 80);
  };
}
export const range = (n, f = (i) => i) => Array.from({ length: n }, (_, i) => f(i));
export const lastIndexWhere = (arr, pred) => { for (let i = arr.length - 1; i >= 0; i--) if (pred(arr[i], i)) return i; return -1; };

// badges
const LABELS = { economically_meaningful: ["meaningful", "b-meaningful"], statistical_anomaly: ["anomaly", "b-anomaly"], pending: ["pending", "b-pending"] };
export function labelBadge(label, text) { const [t, c] = LABELS[label] || [label, "b-neutral"]; return h("span", { class: "badge " + c, title: label.replace(/_/g, " ") }, text || t); }
export function verdictBadge(result) {
  const r = String(result || "").toLowerCase();
  const cls = r === "supported" ? "b-yes" : r.startsWith("not") ? "b-no" : "b-neutral";
  return h("span", { class: "badge " + cls }, r || "no verdict");
}
const DC = { synthetic: "synthetic", historical: "historical · point in time", backtest: "backtest", hindsight: "hindsight · uses later data", "user-upload": "your data", live: "live" };
export function dcBadge(cls, text) { return h("span", { class: `badge dc dc-${cls}`, title: "data class" }, text || DC[cls] || cls); }

// URL hash state
export function readHash() { return Object.fromEntries(new URLSearchParams(location.hash.slice(1))); }
export function writeHash(obj, push = false) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(obj)) if (v != null && v !== "") p.set(k, v);
  const s = "#" + p.toString();
  if (s !== location.hash) history[push ? "pushState" : "replaceState"](null, "", s);
}

export function kvTable(rows) {
  return h("table", { class: "kv" }, h("tbody", null, rows.filter(Boolean).map(([k, v]) => h("tr", null, h("td", null, k), h("td", null, v instanceof Node ? v : num(v))))));
}
export function dataTable(columns, rows, opts = {}) {
  const textCols = new Set(opts.text || []);
  const isText = (c, j) => textCols.has(c) || rows.some((r) => typeof r[j] === "string" && !/^-?\d/.test(r[j]));
  const tcols = columns.map(isText);
  return h("div", { class: "tbl-wrap" + (opts.tall ? " tall" : "") },
    h("table", { class: "tbl" },
      h("thead", null, h("tr", null, columns.map((c, j) => h("th", { class: tcols[j] ? "t" : null, scope: "col" }, c)))),
      h("tbody", null, rows.map((r) => h("tr", null, r.map((v, j) => h("td", { class: tcols[j] ? "t" : null }, v instanceof Node ? v : (opts.fmt ? opts.fmt(v, columns[j]) : num(v)))))))));
}
