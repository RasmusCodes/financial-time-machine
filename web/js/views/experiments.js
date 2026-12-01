// Experiments: pre-registered synthetic and real-data studies, rendered generically from experiments.json tables.
import { h, clear, num, fix, pct, verdictBadge, dcBadge, dataTable, dataURL, link, wilson, kvTable } from "../lib/util.js";
import { chart, alpha, hline } from "../lib/charts.js";

const EXPECTED = [["E1-operating-curves", "Operating characteristics"], ["E2-matched-arl", "Matched-ARL0 comparison"], ["E3-E4-robustness", "Heavy tails, outliers and autocorrelation"],
  ["E5-multiple-changes", "Multiple change points"], ["E6-volatility", "Volatility changes"], ["E7-correlation-beta", "Correlation and relationship breaks"], ["E8-hsmm-vs-hmm", "HSMM versus HMM"],
  ["R1-fundamental-alerts", "Do meaningful alerts persist?"], ["R2-spy-volatility", "SPY volatility regimes"], ["R3-stock-bond-correlation", "Stock-bond correlation regimes"]];
let ctx, E = {}, cur = null, exps = [];

/** pandas 'split' table -> { columns, data, rows (objects) } or null */
function table(e, name) {
  const t = e.tables?.[name];
  if (!t || !Array.isArray(t.columns) || !Array.isArray(t.data)) return null;
  let columns = t.columns.slice(), data = t.data;
  if (Array.isArray(t.index) && t.index.some((v, i) => v !== i)) { columns = ["index", ...columns]; data = data.map((r, i) => [t.index[i], ...r]); }
  return { name, columns, data, rows: data.map((r) => Object.fromEntries(columns.map((c, j) => [c, r[j]]))) };
}
const has = (T, ...cols) => T && cols.every((c) => T.columns.includes(c));
const uniq = (a) => [...new Set(a)];
const isNumCol = (T, c) => T.rows.every((r) => r[c] == null || typeof r[c] === "number");
const dashFor = (g) => (/oracle|shiryaev/i.test(String(g)) ? "dash" : "solid");
const isPostV = (v) => /post.?hoc/i.test(`${v.id} ${v.statement}`);
const isPost = (r) => r.post_hoc === true || r.post_hoc === 1 || String(r.post_hoc).toLowerCase() === "true";
/** label maker for a column: values whose rows are all post hoc (Amendment 1, w = 50 variants) get " (post hoc)" */
function tagger(T, col) {
  const named = (v) => /(^|_)w50($|_)/.test(String(v));     // tables without the column: the amendment's *_w50 names
  if (!col) return { label: (v) => String(v), post: () => false };
  if (!has(T, "post_hoc")) return { label: (v) => (named(v) ? `${v} (post hoc)` : String(v)), post: named };
  const m = new Map();
  for (const r of T.rows) m.set(r[col], (m.has(r[col]) ? m.get(r[col]) : true) && isPost(r));
  return { label: (v) => (m.get(v) ? `${v} (post hoc)` : String(v)), post: (v) => !!m.get(v) };
}
function colorOf(t, i) { return i < 8 ? t.s[i] : t.muted; }   // fixed order; beyond eight series fold to grey

export function mount(panel, c) {
  ctx = c; exps = c.experiments || [];
  E.list = h("nav", { class: "elist", "aria-label": "Experiments" });
  E.body = h("div", { class: "stack" });
  clear(panel, h("div", { class: "exp" }, h("div", { class: "stack" }, E.list,
    h("p", { class: "note" }, "Pre-registered before any result was seen (", link("https://github.com/RasmusCodes/financial-time-machine/blob/main/docs/PREREGISTRATION.md", "pre-registration"), "). Synthetic experiments know the truth; real-data ones replay history point in time.")), E.body));
  const present = new Map(exps.map((e) => [e.experiment_id, e]));
  const ids = uniq([...EXPECTED.map((x) => x[0]), ...exps.map((e) => e.experiment_id)]);
  clear(E.list, ids.map((id) => {
    const e = present.get(id), exp = EXPECTED.find((x) => x[0] === id);
    if (!e) return h("button", { type: "button", disabled: true }, h("span", { class: "e1" }, id), h("span", { class: "small" }, `${exp ? exp[1] + " · " : ""}not in this export yet`));
    const v = (e.verdicts || []).filter((x) => !isPostV(x)), sup = v.filter((x) => String(x.result).toLowerCase() === "supported").length;
    return h("button", { type: "button", "data-id": id, "aria-current": "false", onclick: () => { ctx.setParams("experiments", { exp: id }); select(id); } },
      h("span", { class: "e1" }, id), h("span", { class: "small muted" }, e.title || ""),
      h("span", { class: "e2" }, dcBadge(e.data_class), v.length ? h("span", { class: "badge " + (sup === v.length ? "b-yes" : sup ? "b-neutral" : "b-no") }, `${sup}/${v.length} supported`) : h("span", { class: "badge b-neutral" }, "descriptive")));
  }));
}
export function update(p) {
  const id = exps.some((e) => e.experiment_id === p.exp) ? p.exp : cur || exps[0]?.experiment_id;
  if (id && id !== cur) select(id);
  else if (!id) clear(E.body, h("p", { class: "muted" }, "No experiment results in this export yet."));
}

function select(id) {
  cur = id;
  E.list.querySelectorAll("button[data-id]").forEach((b) => b.setAttribute("aria-current", String(b.dataset.id === id)));
  const e = exps.find((x) => x.experiment_id === id);
  const code = e.code || {};
  const settings = Object.entries(e.settings || {}).map(([k, v]) => [k, typeof v === "object" ? h("span", { class: "mono-wrap" }, JSON.stringify(v)) : v]);
  const metrics = flatten(e.metrics || {});
  clear(E.body,
    h("div", { class: "sh" }, h("h2", null, e.title || id), h("span", { class: "num muted" }, id), dcBadge(e.data_class)),
    h("div", { class: "row small muted num" }, [`run ${e.started_at || "–"} to ${e.finished_at || "–"}`, e.model_version, code.commit ? `code ${code.commit.slice(0, 10)}${code.dirty ? " (uncommitted changes)" : ""}` : null]
      .filter(Boolean).map((s) => h("span", null, s)), link(dataURL(`downloads/${id}__result.json`), "result.json")),
    e.notes ? h("p", { class: "small" }, e.notes) : null,
    (e.verdicts || []).length ? h("section", { class: "card" }, h("h3", null, "Hypotheses"), h("div", { class: "stack", style: "margin-top:8px" }, e.verdicts.map((v) => h("div", { class: "hyp" },
      h("div", { class: "row" }, h("b", { class: "num" }, v.id), verdictBadge(v.result), isPostV(v) ? h("span", { class: "badge b-neutral" }, "post hoc · exploratory") : null), h("p", null, v.statement), v.evidence ? h("div", { class: "ev" }, v.evidence) : null))))
      : h("p", { class: "note" }, "Descriptive experiment: no pre-registered hypothesis."),
    charts(e),
    h("div", { class: "g2" }, settings.length ? h("section", { class: "card" }, h("h3", null, "Settings"), kvTable(settings)) : null,
      metrics.length ? h("section", { class: "card" }, h("h3", null, "Metrics"), kvTable(metrics)) : null),
    h("section", { class: "card" }, h("h3", null, "Tables"), h("div", { class: "stack", style: "margin-top:8px" }, Object.keys(e.tables || {}).map((n) => tableBlock(e, n)))));
  ctx.postHeight();
}
function flatten(o, pre = "", out = []) {
  for (const [k, v] of Object.entries(o)) {
    if (v && typeof v === "object" && !Array.isArray(v) && pre.split(".").length < 3) flatten(v, pre + k + ".", out);
    else out.push([pre + k, Array.isArray(v) ? h("span", { class: "mono-wrap" }, JSON.stringify(v)) : v]);
  }
  return out;
}
function tableBlock(e, name) {
  const T = table(e, name);
  if (!T) return h("p", { class: "muted small" }, `${name}: not in a readable form`);
  const LIMIT = 200, box = h("div");
  const render = (all) => clear(box, dataTable(T.columns, (all ? T.data : T.data.slice(0, LIMIT)).map((r) => r.map((v) => (typeof v === "boolean" ? (v ? "true" : "false") : v))), { tall: true }),
    !all && T.data.length > LIMIT ? h("button", { class: "linkbtn small", type: "button", onclick: () => render(true) }, `show all ${T.data.length} rows`) : null);
  render(false);
  return h("div", null, h("div", { class: "row", style: "margin-bottom:4px" }, h("b", { class: "num" }, name), h("span", { class: "muted small" }, `${T.data.length} rows × ${T.columns.length} columns`),
    link(dataURL(`downloads/${e.experiment_id}__${name}.csv`), "CSV")), box);
}

// ------------------------------------------------------------------ charts chosen by table name and columns
function card(e, title, el, noteText) {
  return h("section", { class: "card" }, h("div", { class: "card-h" }, h("h3", null, title), dcBadge(e.data_class)), el, noteText ? h("p", { class: "note" }, noteText) : null);
}
function charts(e) {
  const out = [], id = e.experiment_id;
  const curves = table(e, "curves");
  if (has(curves, "detector", "delta", "arl0", "ced_mean")) out.push(curvesChart(e, curves));
  const delays = table(e, "delays");
  if (has(delays, "detector", "sadd_mean")) out.push(delayChart(e, delays));
  const rob = table(e, "robustness");
  if (has(rob, "noise", "detector", "arl0_ratio")) {
    out.push(card(e, "ARL0 relative to nominal, by noise", bars(rob, "noise", "detector", "arl0_ratio", { logy: true, ytitle: "ARL0 / nominal", ref: 1 }), "Below 1: false alarms come sooner than calibrated on Gaussian noise. Log scale."));
    if (has(rob, "sadd_mean_delta1")) out.push(card(e, "Mean delay at a one-sd shift, by noise", bars(rob, "noise", "detector", "sadd_mean_delta1", { logy: true, ytitle: "mean SADD (obs)" })));
  }
  const ps = table(e, "prior_sensitivity");
  if (has(ps, "setting", "arl0_mean")) out.push(card(e, "BOCPD prior and hazard misspecification: false-alarm rate", bars(ps, "setting", null, "arl0_mean", { logy: true, ytitle: "mean ARL0 (obs, log)" }),
    "Descriptive: the threshold of the calibrated setting kept fixed while the expected regime length or the prior scale changes. Censored runs cap the mean ARL0 (see censored_share)."));
  const sm = table(e, "summary");
  if (has(sm, "rate", "ci_lo", "ci_hi")) {
    const cat = sm.columns.find((c) => !isNumCol(sm, c)) || sm.columns[0], el = h("div", { class: "chart" });
    chart(el, (t) => ({ height: 280, data: [{ type: "bar", x: sm.rows.map((r) => String(r[cat])), y: sm.rows.map((r) => r.rate), marker: { color: [t.s[0], t.s[1], t.s[2], t.s[3]] },
      text: sm.rows.map((r) => (has(sm, "confirmed", "flags") ? `${r.confirmed}/${r.flags}` : "")), textposition: "outside", textfont: { color: t.ink2, size: 11 },
      error_y: { type: "data", symmetric: false, array: sm.rows.map((r) => r.ci_hi - r.rate), arrayminus: sm.rows.map((r) => r.rate - r.ci_lo), color: t.muted, thickness: 1, width: 4 },
      hovertemplate: "%{x}<br>rate %{y:.3f}<extra></extra>" }], layout: { showlegend: false, yaxis: { range: [0, 1.05], tickformat: ".0%", title: { text: "share confirmed" } }, xaxis: { type: "category" }, margin: { t: 20 } } }));
    out.push(card(e, "Confirmation rate by rule", el, "Error bars: the intervals reported in the table."));
  }
  const pr = table(e, "precision_recall");
  if (has(pr, "method", "f1")) {
    const rows = pr.rows.map((r) => ({ ...r, _m: r.mode ? `${r.method} (${r.mode})` : r.method }));
    out.push(card(e, "F1 by method and noise", bars({ ...pr, rows, columns: [...pr.columns, "_m"] }, "_m", has(pr, "noise") ? "noise" : null, "f1", { ytitle: "F1", err: "f1_se", range: [0, 1.02] }),
      "Online detectors count an alarm within the stated delay of a change; offline segmentations use a small location tolerance (see settings)."));
  }
  const pairs = table(e, "pairs");
  if (has(pairs, "ll_hsmm", "ll_hmm")) out.push(card(e, "Test log-likelihood per pair: HSMM vs HMM", h("div", { class: "g2" }, scatter(pairs, "ll_hmm", "ll_hsmm", "HMM", "HSMM"), has(pairs, "f1_hsmm", "f1_hmm") ? scatter(pairs, "f1_hmm", "f1_hsmm", "HMM boundary F1", "HSMM boundary F1") : h("div")),
    "Each point is one train/test pair; above the diagonal the HSMM is better."));
  if (/^R1/.test(id) || e.metrics?.confirmation_rate) { const c = confirmation(e); if (c) out.push(c); }
  const fl = table(e, "forecast_losses");
  if (has(fl, "forecaster", "qlike")) out.push(card(e, "Forecast loss (QLIKE, lower is better)", bars(fl, "forecaster", has(fl, "period") ? "period" : null, "qlike", { ytitle: "mean QLIKE" })));
  const vt = table(e, "vol_targeting");
  if (has(vt, "strategy", "sharpe")) out.push(card(e, "Volatility targeting: Sharpe ratio after costs", bars(vt, "strategy", has(vt, "period") ? "period" : null, "sharpe", { ytitle: "Sharpe ratio" }),
    "Backtest: historical simulation with the pre-registered costs. Not a recommendation and not a live result."));
  const ls = table(e, "log_scores");
  if (ls) { const cat = ["model", "forecaster", "method"].find((c) => has(ls, c)), val = ["mean_log_score", "mean_log_score_test", "log_score", "score"].find((c) => has(ls, c));
    if (cat && val) out.push(card(e, "Predictive log score (higher is better)", bars(ls, cat, has(ls, "period") ? "period" : null, val, { ytitle: val }))); }
  const pc = table(e, "posterior_corr_weekly");
  if (has(pc, "week", "bocpd_corr", "rolling26_corr")) out.push(card(e, "Weekly stock-bond correlation: BOCPD posterior vs 26-week rolling", lines(pc)));
  return out;
}
function curvesChart(e, T) {
  const deltas = uniq(T.rows.map((r) => r.delta)).sort((a, b) => a - b);
  let d = deltas.includes(1) ? 1 : deltas[0];
  const el = h("div", { class: "chart" });
  const seg = h("div", { class: "seg", role: "group", "aria-label": "Shift size" }, deltas.map((v) => h("button", { type: "button", "aria-pressed": String(v === d), onclick: (ev) => {
    d = v; seg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === ev.currentTarget))); draw(); } }, `δ = ${num(v)}`)));
  const tg = tagger(T, "detector");
  const draw = () => chart(el, (t) => {
    const dets = uniq(T.rows.map((r) => r.detector));
    // Points above ARL0 2,000 are dropped: the null paths are 3,000 long, so larger ARL0 values are censored, and
    // at such high thresholds the delay (averaged over detected changes only) is dominated by the easy cases.
    return { height: 380, data: dets.map((g, i) => { const rs = T.rows.filter((r) => r.detector === g && r.delta === d && r.arl0 > 0 && r.ced_mean > 0
        && r.arl0 <= 2000).sort((a, b) => a.arl0 - b.arl0);
      return { type: "scatter", mode: "lines+markers", name: tg.label(g), x: rs.map((r) => r.arl0), y: rs.map((r) => r.ced_mean),
        customdata: rs.map((r) => (r.detected_share == null ? null : Math.round(100 * r.detected_share))),
        line: { color: colorOf(t, i), width: 1.8, dash: tg.post(g) ? "dot" : dashFor(g) }, marker: { size: 5, color: colorOf(t, i) },
        hovertemplate: `${g}<br>ARL0 %{x:.4g}<br>CED %{y:.4g}<br>detected %{customdata}%<extra></extra>` }; }),
    layout: { xaxis: { type: "log", title: { text: "ARL0 (mean observations to a false alarm, log)" } }, yaxis: { type: "log", title: { text: "mean conditional delay (log)" } }, margin: { t: 40 } } };
  });
  draw();
  return card(e, "Delay vs false-alarm rate (operating curves)", h("div", null, seg, el), "Each point is one threshold. Lower-right is better: rarer false alarms and faster detection. Points with ARL0 above 2,000 are not drawn: the null paths are 3,000 observations long, so larger ARL0 values are censored, and at such thresholds the delay, averaged over detected changes only, reflects the easy cases. Hover shows the share of changes detected.");
}
function delayChart(e, T) {
  const xcol = ["delta", "ratio", "variance_ratio", "shift"].find((c) => has(T, c) && isNumCol(T, c));
  const el = h("div", { class: "chart" });
  if (xcol) {
    const tg = tagger(T, "detector");
    chart(el, (t) => {
      const dets = uniq(T.rows.map((r) => r.detector));
      return { height: 380, data: dets.map((g, i) => { const rs = T.rows.filter((r) => r.detector === g && r.sadd_mean > 0).sort((a, b) => a[xcol] - b[xcol]);
        const ci = has(T, "sadd_ci_lo", "sadd_ci_hi");
        return { type: "scatter", mode: "lines+markers", name: tg.label(g), x: rs.map((r) => r[xcol]), y: rs.map((r) => r.sadd_mean), line: { color: colorOf(t, i), width: 1.8, dash: tg.post(g) ? "dot" : dashFor(g) }, marker: { size: 6, color: colorOf(t, i) },
          error_y: ci ? { type: "data", symmetric: false, array: rs.map((r) => r.sadd_ci_hi - r.sadd_mean), arrayminus: rs.map((r) => r.sadd_mean - r.sadd_ci_lo), color: alpha(colorOf(t, i), 0.6), thickness: 1, width: 3 } : undefined,
          hovertemplate: `${g}<br>${xcol} %{x}<br>mean SADD %{y:.4g}<extra></extra>` }; }),
      layout: { xaxis: { title: { text: xcol === "delta" ? "shift size δ (sd)" : xcol } }, yaxis: { type: "log", title: { text: "mean detection delay (obs, log)" } }, margin: { t: 40 } } };
    });
    return card(e, "Mean detection delay by shift size", el, "Matched false-alarm rate; error bars are the reported intervals. Dashed lines are oracle procedures that know the pre-change parameters.");
  }
  const pretty = (s) => String(s ?? "").replace(/[{}'"]/g, "").replace(/:\s*/g, " ");
  const rows = T.rows.map((r) => ({ ...r, _x: [r.family, pretty(r.setting)].filter((v) => v != null && v !== "").join(" · ") || r.experiment || "" }));
  return card(e, "Mean detection delay by setting", bars({ ...T, rows, columns: [...T.columns, "_x"] }, "_x", "detector", "sadd_mean", { logy: true, ytitle: "mean SADD (obs, log)" }),
    "Matched false-alarm rate within each family; log scale. Detected share and false alarms before the change are in the table below.");
}
function bars(T, xcol, gcol, ycol, o = {}) {
  const el = h("div", { class: "chart" });
  const tx = tagger(T, xcol), tgr = tagger(T, gcol);
  chart(el, (t) => {
    const xs = uniq(T.rows.map((r) => r[xcol])), groups = gcol ? uniq(T.rows.map((r) => r[gcol])) : [null];
    const data = groups.map((g, i) => {
      const rs = xs.map((x) => T.rows.find((r) => r[xcol] === x && (g == null || r[gcol] === g)));
      return { type: "bar", name: g == null ? ycol : tgr.label(g), x: xs.map(tx.label), y: rs.map((r) => (r ? r[ycol] : null)), marker: { color: colorOf(t, i), line: { color: t.surface, width: 1 } },
        error_y: o.err && has(T, o.err) ? { type: "data", array: rs.map((r) => (r ? r[o.err] : null)), color: t.muted, thickness: 1, width: 2 } : undefined,
        hovertemplate: `${g == null ? "" : g + "<br>"}%{x}<br>${ycol} %{y:.4g}<extra></extra>` };
    });
    return { height: 340, data, layout: { barmode: "group", showlegend: groups.length > 1, xaxis: { type: "category", automargin: true }, yaxis: { type: o.logy ? "log" : "linear", title: { text: o.ytitle || ycol }, ...(o.range ? { range: o.range } : {}) },
      shapes: o.ref != null ? [hline(o.ref, t.ink, "dash")] : [], margin: { t: 40 } } };
  });
  return el;
}
function scatter(T, xc, yc, xl, yl) {
  const el = h("div", { class: "chart" });
  chart(el, (t) => {
    const xs = T.rows.map((r) => r[xc]), ys = T.rows.map((r) => r[yc]), all = xs.concat(ys).filter(Number.isFinite), lo = Math.min(...all), hi = Math.max(...all);
    return { height: 300, data: [{ type: "scatter", mode: "lines", x: [lo, hi], y: [lo, hi], name: "equal", line: { color: t.muted, dash: "dash", width: 1 }, hoverinfo: "skip" },
      { type: "scatter", mode: "markers", x: xs, y: ys, name: "pair", text: T.rows.map((r) => (r.seed != null ? `seed ${r.seed}` : "")), marker: { size: 8, color: t.s[0], line: { color: t.surface, width: 1.5 } },
        hovertemplate: `%{text}<br>${xl} %{x:.4g}<br>${yl} %{y:.4g}<extra></extra>` }],
    layout: { showlegend: false, xaxis: { title: { text: xl } }, yaxis: { title: { text: yl } }, margin: { t: 16 } } };
  });
  return el;
}
function lines(T) {
  const el = h("div", { class: "chart" });
  chart(el, (t) => ({ height: 340, data: [
    { type: "scatter", mode: "lines", name: "BOCPD posterior mean correlation", x: T.rows.map((r) => r.week), y: T.rows.map((r) => r.bocpd_corr), line: { color: t.s[0], width: 1.5 } },
    { type: "scatter", mode: "lines", name: "26-week rolling correlation", x: T.rows.map((r) => r.week), y: T.rows.map((r) => r.rolling26_corr), line: { color: t.s[1], width: 1.2 } }],
  layout: { yaxis: { title: { text: "correlation" }, zeroline: true }, margin: { t: 40 } } }));
  return el;
}
function rateOf(v) {
  if (v == null) return null;
  if (typeof v === "number") return { p: v };
  const k = v.confirmed ?? v.k ?? v.successes ?? null, n = v.n ?? v.total ?? v.count ?? null;
  const p = v.rate ?? v.p ?? (k != null && n ? k / n : null);
  return p == null ? null : { p, k, n };
}
function confirmation(e) {
  const m = e.metrics?.confirmation_rate || {}, A = table(e, "alerts"), items = [];
  for (const [key, lab, name] of [["meaningful", "economically_meaningful", "economically meaningful"], ["anomaly", "statistical_anomaly", "statistical anomaly"]]) {
    let r = null;
    if (has(A, "label", "confirmed")) {
      const sub = A.rows.filter((x) => x.label === lab && x.confirmed != null && x.confirmed !== "");
      const k = sub.filter((x) => x.confirmed === true || x.confirmed === 1 || String(x.confirmed).toLowerCase() === "true").length;
      if (sub.length) r = { p: k / sub.length, k, n: sub.length };
    }
    r = r || rateOf(m[key]);
    if (r) items.push({ name, ...r, ci: r.k != null && r.n ? wilson(r.k, r.n) : null });
  }
  if (!items.length) return null;
  const base = rateOf(m.base_rate_two_sided ?? m.base_rate);
  const el = h("div", { class: "chart" });
  chart(el, (t) => ({ height: 300, data: [{ type: "bar", x: items.map((i) => i.name), y: items.map((i) => i.p), marker: { color: [t.s[0], t.s[3]] },
    text: items.map((i) => (i.n ? `${i.k}/${i.n}` : "")), textposition: "outside", textfont: { color: t.ink2, size: 11 },
    error_y: items.some((i) => i.ci) ? { type: "data", symmetric: false, array: items.map((i) => (i.ci ? i.ci[1] - i.p : 0)), arrayminus: items.map((i) => (i.ci ? i.p - i.ci[0] : 0)), color: t.muted, thickness: 1, width: 4 } : undefined,
    hovertemplate: "%{x}<br>confirmation rate %{y:.3f}<extra></extra>" }],
  layout: { showlegend: false, yaxis: { range: [0, 1.05], title: { text: "share confirmed" }, tickformat: ".0%" }, xaxis: { type: "category" }, margin: { t: 20 },
    shapes: base ? [hline(base.p, t.ink, "dash")] : [], annotations: base ? [{ x: 1, xref: "paper", y: base.p, yref: "y", text: `unconditional rate of material moves ${pct(base.p)}`, showarrow: false, xanchor: "right", yanchor: "bottom", font: { size: 10.5, color: t.ink2 } }] : [] } }));
  return card(e, "Confirmation rate of alerts four quarters on", el, items.some((i) => i.ci) ? "Error bars: 90% Wilson intervals from the counts shown above the bars." : "Counts were not exported, so no interval is shown.");
}
