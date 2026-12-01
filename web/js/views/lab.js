// Detector lab: run every online detector and PELT on a monitor series, synthetic data, an uploaded CSV or pasted numbers.
import { h, clear, num, fix, pct, dcBadge, debounce, download, toCSV, parseCSV, getJSON, range, dataTable } from "../lib/util.js";
import { chart, alpha } from "../lib/charts.js";
import { simulate, standardise, NOISE } from "../lib/sim.js";

let ctx, E = {}, src = "synthetic", data = null, res = null, uploads = null;
const P = {
  syn: { n: 600, cps: "150, 300, 450", shifts: "1, -1.5, 0.75", kind: "mean", noise: "gaussian", seed: 7 },
  bocpd: { lam: 100, w: 10, thr: 0.5, burn: 20, model: "mean" },
  cusum: { k: 0.5, h: 5 }, ph: { delta: 0.25, lam: 8 }, glr: { W: 100, thr: 8 }, tw: { w: 10, W: 40, thr: 4 },
  pelt: { mult: 1, cost: "meanvar", min: 5 }, ev: { maxDelay: 50 },
};
const DET = [["bocpd", "BOCPD", "P(new regime within w)"], ["cusum", "Self-starting CUSUM", "statistic"], ["ph", "Page-Hinkley", "statistic (standardised data)"],
  ["glr", "GLR (window-limited)", "statistic on self-starting scores"], ["tw", "Two-window test", "|t| statistic"]];
const recompute = debounce(run, 160);

function numIn(g, k, label, step, min, max) {
  const el = h("input", { type: "number", step, min, max, value: P[g][k], "aria-label": label,
    oninput: () => { const v = parseFloat(el.value); if (Number.isFinite(v)) { P[g][k] = v; g === "syn" ? makeData() : recompute(); } } });
  return h("label", { class: "field" }, h("span", null, label), el);
}
function selIn(g, k, label, opts) {
  const el = h("select", { "aria-label": label, onchange: () => { P[g][k] = el.value; g === "syn" ? makeData() : recompute(); } },
    opts.map(([v, t]) => h("option", { value: v, selected: P[g][k] === v ? true : null }, t)));
  return h("label", { class: "field" }, h("span", null, label), el);
}
const fs = (legend, ...kids) => h("fieldset", { class: "fs" }, h("legend", null, legend), kids);

export function mount(panel, c) {
  ctx = c;
  E.srcSeg = h("div", { class: "seg", role: "group", "aria-label": "Data source" },
    [["synthetic", "Synthetic"], ["monitor", "Monitor series"], ["csv", "CSV upload"], ["paste", "Paste numbers"]].map(([v, t]) =>
      h("button", { type: "button", "data-v": v, "aria-pressed": String(v === src), onclick: () => setSrc(v) }, t)));
  E.srcBox = h("div", { class: "row", style: "align-items:flex-end" });
  E.status = h("div", { class: "row small" });
  E.arl = h("div", { class: "hint" });
  E.chart = h("div", { class: "chart" });
  E.table = h("div");
  E.dl = h("div", { class: "row" },
    h("button", { class: "btn", type: "button", onclick: () => res && download("ftm-lab-results.csv", resultsCSV()) }, "Download results (CSV)"),
    h("button", { class: "btn", type: "button", onclick: () => res && download("ftm-lab-results.json", JSON.stringify(resultsJSON(), null, 1), "application/json") }, "Download results (JSON)"));
  clear(panel, h("div", { class: "stack" },
    h("p", { class: "lead" }, "Run the online detectors and an offline segmentation side by side, change any setting and see the statistics recomputed in your browser by the same code as the Python package (a line-by-line port, checked to 1e-14)."),
    h("section", { class: "card" }, h("div", { class: "row", style: "margin-bottom:8px" }, h("h3", null, "Data"), E.srcSeg), E.srcBox, E.status),
    h("div", { class: "ctlgrid" },
      fs("BOCPD", h("div", { class: "row" }, numIn("bocpd", "lam", "expected regime length", 10, 2, 100000), numIn("bocpd", "w", "alarm window w", 1, 1, 500),
        numIn("bocpd", "thr", "threshold", 0.01, 0.01, 1), numIn("bocpd", "burn", "burn-in", 1, 0, 5000), selIn("bocpd", "model", "model", [["mean", "mean (NIG)"], ["variance", "variance (zero mean)"]])),
      h("div", { class: "hint" }, "Alarm when P(r_t < w) ≥ threshold; data standardised with a training window.")),
      fs("Self-starting CUSUM", h("div", { class: "row" }, numIn("cusum", "k", "k", 0.05, 0, 3), numIn("cusum", "h", "h", 0.1, 0.1, 30)), E.arl),
      fs("Page-Hinkley", h("div", { class: "row" }, numIn("ph", "delta", "δ", 0.05, 0, 5), numIn("ph", "lam", "threshold λ", 0.5, 0.1, 500)), h("div", { class: "hint" }, "On standardised data; minimum 30 observations.")),
      fs("GLR", h("div", { class: "row" }, numIn("glr", "W", "window", 5, 2, 2000), numIn("glr", "thr", "threshold", 0.5, 0.1, 500)), h("div", { class: "hint" }, "Window-limited GLR for a mean shift on Hawkins’ self-starting scores.")),
      fs("Two-window test", h("div", { class: "row" }, numIn("tw", "w", "recent w", 1, 2, 500), numIn("tw", "W", "reference W", 1, 2, 2000), numIn("tw", "thr", "|t| threshold", 0.1, 0.1, 50))),
      fs("PELT (offline)", h("div", { class: "row" }, numIn("pelt", "mult", "penalty × BIC", 0.1, 0.01, 100), selIn("pelt", "cost", "cost", [["meanvar", "mean and variance"], ["mean", "mean (σ = 1)"]]),
        numIn("pelt", "min", "min segment", 1, 1, 1000)), h("div", { class: "hint" }, dcBadge("hindsight"), " uses all data.")),
      fs("Evaluation", h("div", { class: "row" }, numIn("ev", "maxDelay", "max delay (obs)", 1, 1, 10000)), h("div", { class: "hint" }, "An alarm detects a true change if it comes at or after it, before the next one and within the max delay."))),
    h("section", { class: "card" }, h("div", { class: "card-h" }, h("h3", null, "Statistics and alarms"), E.dc = h("span")), E.chart),
    h("section", { class: "card" }, h("div", { class: "card-h" }, h("h3", null, "Detections"), E.dl), E.table)));
  renderSrc();
  makeData();
}

function setSrc(v) {
  src = v;
  E.srcSeg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === v)));
  renderSrc();
  if (v === "synthetic") makeData();
}
function status(...kids) { clear(E.status, ...kids); }

function renderSrc() {
  if (src === "synthetic") {
    const txt = (k, label) => { const el = h("input", { type: "text", value: P.syn[k], size: 16, "aria-label": label, oninput: () => { P.syn[k] = el.value; makeData(); } }); return h("label", { class: "field" }, h("span", null, label), el); };
    clear(E.srcBox, numIn("syn", "n", "length", 50, 30, 20000), txt("cps", "change points (indices)"), txt("shifts", "shifts (sd) / variance ratios"),
      selIn("syn", "kind", "change type", [["mean", "mean shift"], ["variance", "variance ratio"]]), selIn("syn", "noise", "noise", NOISE), numIn("syn", "seed", "seed", 1, 0, 1e9),
      h("button", { class: "btn", type: "button", onclick: () => { P.syn.seed = (P.syn.seed * 7919 + 17) % 1000003; renderSrc(); makeData(); } }, "New seed"));
  } else if (src === "monitor") {
    const ok = ctx.index.series.filter((s) => s.status === "ok" && (s.model === "mean" || s.model === "ar1"));
    const el = h("select", { "aria-label": "Monitor series", onchange: () => loadMonitor(el.value) }, h("option", { value: "" }, "Choose a series…"),
      [...new Set(ok.map((s) => s.entity))].map((e) => h("optgroup", { label: e }, ok.filter((s) => s.entity === e).map((s) => h("option", { value: s.file }, `${s.entity} · ${s.label} (${s.freq}, n ${s.n})`)))));
    clear(E.srcBox, h("label", { class: "field", style: "max-width:100%" }, h("span", null, "Series"), el));
    status(h("span", { class: "muted" }, "Pick a public series. The lab runs on the full history (not point in time); use the Monitor tab for the replay."));
  } else if (src === "csv") {
    const file = h("input", { type: "file", accept: ".csv,text/csv,text/plain", "aria-label": "CSV file", onchange: async () => { if (file.files[0]) loadCSV(await file.files[0].text(), file.files[0].name); } });
    clear(E.srcBox, h("label", { class: "field" }, h("span", null, "CSV file (date,value[,series] or one column)"), file));
    status(h("span", { class: "muted" }, "Parsed in your browser; nothing is uploaded anywhere."));
  } else {
    const ta = h("textarea", { rows: 4, placeholder: "e.g. 0.1, 0.3, -0.2, 1.8, 2.1 ...", "aria-label": "Numbers", oninput: debounce(() => loadPaste(ta.value), 300) });
    clear(E.srcBox, h("label", { class: "field", style: "width:100%" }, h("span", null, "Numbers separated by commas, spaces or new lines"), ta));
    status(h("span", { class: "muted" }, "Paste at least 10 numbers."));
  }
}

function list(s) { return String(s).split(/[\s,;]+/).filter(Boolean).map(Number).filter(Number.isFinite); }
function makeData() {
  if (src !== "synthetic") return;
  const S = P.syn, n = Math.max(30, Math.min(20000, Math.round(S.n)));
  const sim = simulate({ n, cps: list(S.cps), shifts: list(S.shifts), noise: S.noise, seed: Math.round(S.seed), kind: S.kind });
  data = { x: sim.x, dates: null, cps: sim.cps, level: sim.level, sd: sim.sd, kind: S.kind, label: `synthetic, ${S.kind === "mean" ? "mean shifts" : "variance changes"}, ${NOISE.find((z) => z[0] === S.noise)[1]} noise, seed ${S.seed}`, dc: "synthetic" };
  status(h("span", { class: "muted" }, `${n} observations, true change points at ${sim.cps.join(", ") || "none"} (known, so detections can be scored).`));
  recompute();
}
async function loadMonitor(file) {
  if (!file) return;
  status(h("span", { class: "muted" }, "Loading…"));
  try {
    const s = await getJSON("monitor/" + file);
    const obs = (s.observations || []).filter((o) => typeof o.value === "number");
    if (obs.length < 10) { status(h("span", { class: "warn" }, "This series does not publish its values (third-party inputs); choose another.")); return; }
    data = { x: obs.map((o) => o.value), dates: obs.map((o) => o.date), cps: null, label: `${s.entity} · ${s.label} (${s.unit})`, dc: "historical" };
    status(dcBadge("historical", "historical · full history"), h("span", { class: "muted" }, `${obs.length} observations, ${obs[0].date} to ${obs[obs.length - 1].date}. True change points are unknown, so no error table.`));
    recompute();
  } catch (err) { status(h("span", { class: "warn" }, err.message)); }
}
function loadPaste(text) {
  const tokens = text.split(/[\s,;]+/).filter(Boolean), x = tokens.map(Number).filter(Number.isFinite), bad = tokens.length - x.length;
  if (x.length < 10) { status(h("span", { class: "warn" }, `Only ${x.length} number(s) found; at least 10 are needed.`)); return; }
  data = { x, dates: null, cps: null, label: `pasted numbers (${x.length})`, dc: "user-upload" };
  status(dcBadge("user-upload"), h("span", { class: "muted" }, `${x.length} numbers`), bad ? h("span", { class: "warn" }, `${bad} token(s) were not numbers and were skipped.`) : null);
  recompute();
}

/** Long (date,value[,series]), wide (date,<s1>,<s2>...) or a single column; returns the series and warnings. */
export function parseUpload(text) {
  const rows = parseCSV(text), warn = [];
  if (!rows.length) return { series: new Map(), warn: ["the file is empty"] };
  const isNum = (s) => s != null && String(s).trim() !== "" && Number.isFinite(+s);
  const isDate = (s) => /^\d{4}-\d{1,2}(-\d{1,2})?/.test(String(s).trim()) || (!isNum(s) && !Number.isNaN(Date.parse(s)));
  let head = null;
  if (rows[0].some((c) => !isNum(c) && !isDate(c))) head = rows.shift().map((c) => c.trim().toLowerCase());
  const width = Math.max(...rows.map((r) => r.length));
  let di = -1, vcols = [], si = -1;
  if (head) {
    di = head.indexOf("date"); si = head.indexOf("series");
    const vi = head.indexOf("value");
    vcols = vi >= 0 ? [vi] : head.map((_, i) => i).filter((i) => i !== di && i !== si && !["entity", "known_at"].includes(head[i]));
    if (vi < 0 && vcols.length > 1) warn.push(`wide format: ${vcols.length} value columns read as separate series`);
  } else if (width === 1) vcols = [0];
  else if (rows.length && isDate(rows[0][0]) && !isNum(rows[0][0])) { di = 0; vcols = [1]; si = width > 2 ? 2 : -1; }
  else { vcols = [0]; warn.push("no header and no date column: using the first column as the values"); }
  const series = new Map();
  let skipped = 0;
  for (const r of rows) for (const vi of vcols) {
    const name = si >= 0 && vcols.length === 1 ? (r[si] || "series").trim() : head && vcols.length > 1 ? head[vi] : "series";
    const v = r[vi];
    if (!isNum(v)) { skipped++; continue; }
    if (!series.has(name)) series.set(name, []);
    series.get(name).push({ d: di >= 0 ? String(r[di]).trim() : null, v: +v });
  }
  if (skipped) warn.push(`${skipped} row(s) without a numeric value were skipped`);
  for (const [name, pts] of series) {
    if (pts[0]?.d != null) {
      if (pts.some((p, i) => i && p.d < pts[i - 1].d)) { pts.sort((a, b) => (a.d < b.d ? -1 : a.d > b.d ? 1 : 0)); warn.push(`${name}: rows were not in date order and were sorted`); }
      const seen = new Set(), keep = pts.filter((p) => (seen.has(p.d) ? false : seen.add(p.d)));
      if (keep.length < pts.length) { warn.push(`${name}: ${pts.length - keep.length} repeated date(s); the first value was kept`); series.set(name, keep); }
    }
  }
  return { series, warn };
}
function loadCSV(text, fname) {
  uploads = parseUpload(text);
  const names = [...uploads.series.keys()];
  const use = (name) => {
    const pts = uploads.series.get(name);
    if (!pts || pts.length < 10) { status(h("span", { class: "warn" }, `${name}: only ${pts ? pts.length : 0} values; at least 10 are needed.`), ...uploads.warn.map((w) => h("span", { class: "warn" }, w))); return; }
    data = { x: pts.map((p) => p.v), dates: pts[0].d != null ? pts.map((p) => p.d) : null, cps: null, label: `${fname} · ${name}`, dc: "user-upload" };
    status(dcBadge("user-upload"), h("span", { class: "muted" }, `${pts.length} values${data.dates ? `, ${data.dates[0]} to ${data.dates[data.dates.length - 1]}` : ""}`),
      names.length > 1 ? sel : null, ...uploads.warn.map((w) => h("span", { class: "warn" }, w)));
    recompute();
  };
  const sel = h("select", { "aria-label": "Series in the file", onchange: () => use(sel.value) }, names.map((nm) => h("option", { value: nm }, nm)));
  if (!names.length) { status(h("span", { class: "warn" }, "No numeric values found."), ...uploads.warn.map((w) => h("span", { class: "warn" }, w))); return; }
  use(names[0]);
}

function run() {
  const F = window.FTM;
  E.arl.textContent = `Expected false alarm every ${num(F.arlTwoSided(P.cusum.k, P.cusum.h), 3)} obs under i.i.d. Gaussian noise (Brook-Evans ARL0, two-sided).`;
  if (!data || data.x.length < 10) return;
  const x = data.x, n = x.length, train = Math.max(10, Math.min(50, Math.floor(n / 4)));
  const st = standardise(x, train), z = st.z, b = P.bocpd;
  const zb = b.model === "variance" ? z.map((v) => v - F.mean(z.slice(0, train))) : z;
  const model = b.model === "variance" ? F.zeroMeanIGModel(2, 1) : F.nigModel(0, 0.05, 2, 1);
  const t0 = performance.now();
  const bo = F.bocpd(zb, model, Math.max(b.lam, 1.01), { window: Math.max(1, Math.round(b.w)), threshold: b.thr, burnIn: Math.round(b.burn), refractory: Math.max(1, Math.round(b.w)), maxRuns: 300, storeMax: 1 });
  const cu = F.selfStartingCusum(x, P.cusum.k, P.cusum.h, 4);
  const ph = F.pageHinkley(z, P.ph.delta, P.ph.lam, 1, 30, "both");
  const glr = F.glrMeanOnline(F.selfStartingTransform(x, 3), Math.max(2, Math.round(P.glr.W)), P.glr.thr);
  const tw = F.twoWindowMean(x, Math.max(2, Math.round(P.tw.w)), Math.max(2, Math.round(P.tw.W)), P.tw.thr);
  const cost = F.makeCost(z, P.pelt.cost, P.pelt.cost === "mean" ? { sigma2: 1 } : { add: 1e-4 });
  const pen = P.pelt.mult * F.bicPenalty(n, cost.nParams), pe = F.pelt(cost, pen, Math.max(1, Math.round(P.pelt.min)));
  res = { n, train, st, ms: performance.now() - t0, pen, pe,
    det: { bocpd: { stat: bo.recent, thr: b.thr, alarms: bo.alarms, loc: bo.locations }, cusum: { stat: cu.statistic, thr: P.cusum.h, alarms: cu.alarms, loc: cu.locations },
      ph: { stat: ph.statistic, thr: P.ph.lam, alarms: ph.alarms, loc: ph.alarms }, glr: { stat: glr.statistic, thr: P.glr.thr, alarms: glr.alarms, loc: glr.locations },
      tw: { stat: tw.statistic.map((v) => (Number.isFinite(v) ? Math.abs(v) : null)), thr: P.tw.thr, alarms: tw.alarms, loc: tw.locations } } };
  res.eval = data.cps ? evaluate() : null;
  draw(); table();
}
function evaluate() {
  const F = window.FTM, md = Math.max(1, Math.round(P.ev.maxDelay)), cps = data.cps, rows = [];
  for (const [k, name] of DET) { const m = F.matchOnline(res.det[k].alarms, cps, res.n, md); rows.push({ name, alarms: m.alarms, tp: m.truePositives, fp: m.falseAlarms, fn: m.missed, precision: m.precision, recall: m.recall, delay: m.meanDelay }); }
  const est = res.pe.changepoints, used = new Set();     // offline: nearest unused estimate within the tolerance, either side
  let tp = 0;
  for (const c of cps) {
    let best = -1;
    est.forEach((e, i) => { if (!used.has(i) && Math.abs(e - c) <= md && (best < 0 || Math.abs(e - c) < Math.abs(est[best] - c))) best = i; });
    if (best >= 0) { used.add(best); tp++; }
  }
  rows.push({ name: "PELT (offline, ±max delay)", alarms: est.length, tp, fp: est.length - tp, fn: cps.length - tp, precision: est.length ? tp / est.length : NaN, recall: cps.length ? tp / cps.length : NaN, delay: NaN });
  return rows;
}

function draw() {
  const x = data.x, n = x.length, xs = data.dates || range(n), D = res.det;
  E.dc.replaceChildren(dcBadge(data.dc), " ", h("span", { class: "muted small" }, data.label));
  const dom = [[0.72, 1], [0.575, 0.695], [0.43, 0.55], [0.285, 0.405], [0.14, 0.26], [0, 0.115]];
  chart(E.chart, (t) => {
    const col = [t.s[0], t.s[1], t.s[2], t.s[3], t.s[4]];
    const data_ = [{ type: "scatter", mode: "lines", x: xs, y: x, name: "data", line: { color: t.ink2, width: 1 }, hovertemplate: "%{x}<br>%{y:.4g}<extra></extra>" }];
    if (data.level) {
      if (data.kind === "variance") ["+", "−"].forEach((sgn, j) => data_.push({ type: "scatter", mode: "lines", x: xs, y: data.level.map((m, i) => m + (j ? -2 : 2) * data.sd[i]), name: "true ±2 sd", showlegend: !j, legendgroup: "truth", line: { color: t.ink, width: 1.2, dash: "dot" }, hoverinfo: "skip" }));
      else data_.push({ type: "scatter", mode: "lines", x: xs, y: data.level, name: "true mean", line: { color: t.ink, width: 1.4, dash: "dot", shape: "hv" }, hoverinfo: "skip" });
    }
    const b = [0, ...res.pe.changepoints, n], px = [], py = [];
    for (let j = 0; j + 1 < b.length; j++) { const seg = x.slice(b[j], b[j + 1]); px.push(xs[b[j]]); py.push(seg.reduce((a, v) => a + v, 0) / seg.length); }
    px.push(xs[n - 1]); py.push(py[py.length - 1]);
    data_.push({ type: "scatter", mode: "lines", x: px, y: py, name: `PELT segments (${res.pe.changepoints.length} changes, offline)`, line: { color: t.hind, width: 1.6, dash: "dash", shape: "hv" }, hovertemplate: "%{x}<br>segment mean %{y:.4g}<extra></extra>" });
    const shapes = (data.cps || []).map((c) => ({ type: "line", xref: "x", yref: "paper", x0: xs[c], x1: xs[c], y0: 0, y1: 1, line: { color: alpha(t.ink, 0.35), width: 1, dash: "dot" } }));
    const ann = [];
    const lay = { xaxis: { anchor: "y6", type: data.dates ? "date" : "linear", title: { text: data.dates ? "" : "t" } }, yaxis: { domain: dom[0], title: { text: "value" } } };
    DET.forEach(([k, name, what], j) => {
      const ax = "y" + (j + 2), d = D[k], st = d.stat;
      data_.push({ type: "scatter", mode: "lines", x: xs, y: st, xaxis: "x", yaxis: ax, name, showlegend: false, line: { color: col[j], width: 1.2 }, hovertemplate: `%{x}<br>${name}: %{y:.3g}<extra></extra>` });
      data_.push({ type: "scatter", mode: "markers", x: d.alarms.map((i) => xs[i]), y: d.alarms.map((i) => st[i]), xaxis: "x", yaxis: ax, name: name + " alarm", showlegend: false,
        marker: { color: t.alarm, size: 7, symbol: "triangle-up", line: { color: t.surface, width: 1 } }, hovertemplate: `%{x}<br>${name} alarm<extra></extra>` });
      shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, yref: ax, y0: d.thr, y1: d.thr, line: { color: alpha(t.alarm, 0.8), width: 1, dash: "dash" } });
      lay["yaxis" + (j + 2)] = { domain: dom[j + 1], anchor: "x", rangemode: "tozero", ...(k === "bocpd" ? { range: [0, 1.02] } : {}) };
      ann.push({ text: `<b>${name}</b> · ${what} · ${d.alarms.length} alarm(s)`, xref: "paper", yref: "paper", x: 0, y: dom[j + 1][1], xanchor: "left", yanchor: "bottom", showarrow: false, font: { size: 10.5, color: t.ink2 } });
    });
    return { height: 900, data: data_, layout: { ...lay, shapes, annotations: ann, margin: { t: 34, l: 54 }, hovermode: "closest" } };
  });
}

function table() {
  const D = res.det, xs = data.dates;
  const at = (i) => (xs ? xs[i] : i);
  const rows = res.eval
    ? res.eval.map((r) => [r.name, r.alarms, r.tp, r.fp, r.fn, Number.isFinite(r.precision) ? pct(r.precision, 0) : "–", Number.isFinite(r.recall) ? pct(r.recall, 0) : "–", Number.isFinite(r.delay) ? fix(r.delay, 1) : "–"])
    : DET.map(([k, name]) => [name, D[k].alarms.length, D[k].alarms.slice(0, 8).map(at).join(", ") + (D[k].alarms.length > 8 ? " …" : ""), D[k].loc.slice(0, 8).map(at).join(", ")])
      .concat([["PELT (offline)", res.pe.changepoints.length, "–", res.pe.changepoints.slice(0, 12).map(at).join(", ")]]);
  const cols = res.eval ? ["Detector", "Alarms", "True pos.", "False pos.", "Missed", "Precision", "Recall", "Mean delay"] : ["Detector", "Alarms", "Alarm times", "Estimated change times"];
  clear(E.table, dataTable(cols, rows, { text: ["Detector", "Alarm times", "Estimated change times"] }),
    h("p", { class: "note" }, `Standardised with the median and robust scale of the first ${res.st.n} observations (BOCPD, Page-Hinkley, PELT); CUSUM and GLR use Hawkins’ self-starting scores and the two-window test is scale-free. PELT penalty ${fix(res.pen, 2)} (${num(P.pelt.mult)} × BIC). Computed in ${fix(res.ms, 0)} ms.`,
      res.eval ? " Each detector runs once on this path, so these counts are one draw, not operating characteristics; the Experiments tab has those." : ""));
}

function resultsCSV() {
  const n = res.n, D = res.det, cols = ["t", "date", "value", "z", "true_level", "true_sd"], seg = new Array(n).fill(0);
  res.pe.changepoints.forEach((c) => { for (let i = c; i < n; i++) seg[i]++; });
  for (const [k] of DET) cols.push(`${k}_stat`, `${k}_alarm`);
  cols.push("pelt_segment");
  const al = Object.fromEntries(DET.map(([k]) => [k, new Set(D[k].alarms)]));
  const rows = range(n, (i) => [i, data.dates ? data.dates[i] : "", data.x[i], res.st.z[i], data.level ? data.level[i] : "", data.sd ? data.sd[i] : "",
    ...DET.flatMap(([k]) => [D[k].stat[i], al[k].has(i) ? 1 : 0]), seg[i]]);
  return toCSV(cols, rows);
}
function resultsJSON() {
  return { generator: "financial-time-machine web lab", data_class: data.dc, source: data.label, n: res.n, settings: P, true_changepoints: data.cps,
    standardisation: { median: res.st.m, robust_scale: res.st.s, training_obs: res.st.n },
    detectors: Object.fromEntries(DET.map(([k, name]) => [k, { name, alarms: res.det[k].alarms, locations: res.det[k].loc, threshold: res.det[k].thr }])),
    pelt: { penalty: res.pen, changepoints: res.pe.changepoints }, evaluation: res.eval };
}
