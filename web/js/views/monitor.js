// Monitor ("time machine"): one series at a time, replayed as of any publication date.
import { h, clear, num, fix, pval, link, labelBadge, dcBadge, kvTable, dataTable, getJSON, rafThrottle, range, lastIndexWhere } from "../lib/util.js";
import { chart, hline, vline, note, alpha, seqScale } from "../lib/charts.js";

let ctx, meta, E = {}, P = null;
let sel = { entity: null, metric: null, asof: null, alert: null };
const byEntity = new Map(), openEv = new Set();
const sg = (v, s = 3) => (v == null || !Number.isFinite(v) ? "–" : (v > 0 ? "+" : "") + num(v, s));
const LEVEL_KEYS = new Set(["mean", "sd", "median", "mad_sd"]);

function entityName(e) {
  const c = (meta.companies || []).find((x) => x.ticker === e);
  if (c) return `${e} · ${c.name}`;
  if (e.startsWith("FRED:")) {
    const id = e.slice(5);
    for (const co of meta.companies || []) for (const v of Object.values(co.industry || {})) if (v.fred === id) return `${id} · ${v.label}`;
    return e;
  }
  return { MARKET: "MARKET · credit spreads, stock-bond correlation", SPY: "SPY · S&P 500 ETF" }[e] || e;
}

export function mount(panel, c) {
  ctx = c; meta = c.meta;
  for (const s of c.index.series) { if (!byEntity.has(s.entity)) byEntity.set(s.entity, []); byEntity.get(s.entity).push(s); }
  const order = Object.keys(meta.metrics || {});
  for (const list of byEntity.values()) list.sort((a, b) => order.indexOf(a.metric) - order.indexOf(b.metric));
  const tick = (meta.companies || []).map((x) => x.ticker).filter((t) => byEntity.has(t)), keys = [...byEntity.keys()];
  const groups = [["Companies", tick], ["Industry", keys.filter((e) => e.startsWith("FRED:"))], ["Market", keys.filter((e) => !tick.includes(e) && !e.startsWith("FRED:"))]];
  E.entity = h("select", { "aria-label": "Entity", onchange: () => choose(E.entity.value, null) },
    groups.filter((g) => g[1].length).map(([g, list]) => h("optgroup", { label: g }, list.map((e) => h("option", { value: e }, entityName(e))))));
  E.enote = h("div");
  E.slist = h("div", { class: "slist", role: "list" });
  E.head = h("div", { class: "stack" });
  E.range = h("input", { type: "range", min: 0, max: 0, value: 0, step: 1, "aria-label": "As known on (publication date)" });
  E.date = h("span", { class: "tm-date" });
  E.info = h("div", { class: "tm-info" });
  const stepBtn = (d, text, label) => h("button", { class: "btn", type: "button", "aria-label": label, onclick: () => { E.range.value = +E.range.value + d; onSlide(); } }, text);
  E.tm = h("div", { class: "tm" },
    h("div", null, h("div", { class: "lbl" }, "As known on"), E.date),
    E.range,
    h("div", { class: "row" }, stepBtn(-1, "◀", "Previous publication date"), stepBtn(1, "▶", "Next publication date"),
      h("button", { class: "btn", type: "button", onclick: () => { E.range.value = E.range.max; onSlide(); } }, "Today")),
    E.info);
  E.range.addEventListener("input", rafThrottle(onSlide));
  E.cMain = h("div", { class: "chart" }); E.cProb = h("div", { class: "chart" }); E.cHeat = h("div", { class: "chart" }); E.cCusum = h("div", { class: "chart" });
  E.mainNote = h("p", { class: "note" }); E.heatBox = h("div"); E.cusumBox = h("div");
  E.alerts = h("div"); E.ba = h("div"); E.proc = h("div"); E.prov = h("div");
  const card = (title, badges, ...kids) => h("section", { class: "card" }, h("div", { class: "card-h" }, h("h3", null, title), badges), kids);
  clear(panel, h("div", { class: "mon" },
    h("aside", { class: "side" }, h("label", { class: "field" }, h("span", null, "Entity"), E.entity), E.enote, h("div", { class: "lbl" }, "Series"), E.slist),
    h("div", { class: "stack", id: "mon-main" }, E.head, E.tm, E.body = h("div", { class: "stack" },
      card("Series, online regime and hindsight segmentation", [dcBadge("historical"), dcBadge("hindsight", "hindsight overlay")], E.cMain, E.mainNote),
      h("div", { class: "g2" },
        card("Change probability", [dcBadge("historical"), dcBadge("hindsight", "hindsight bars")], E.cProb, E.probNote = h("p", { class: "note" })),
        card("Run-length posterior", [dcBadge("historical")], E.heatBox)),
      card("Self-starting CUSUM cross-check", [dcBadge("historical")], E.cusumBox),
      card("Alerts", [dcBadge("historical")], E.alerts),
      card("Before vs after", [dcBadge("historical")], E.ba),
      h("div", { class: "g2" }, card("Process estimate", [dcBadge("hindsight", "descriptive · all data")], E.proc), card("Provenance", null, E.prov))))));
}

function choose(entity, metric) {
  ctx.setParams("monitor", { entity, metric: metric || undefined });
  return update({ entity, metric });
}

export async function update(p) {
  const entity = byEntity.has(p.entity) ? p.entity : byEntity.has(sel.entity) ? sel.entity : byEntity.has("NVDA") ? "NVDA" : [...byEntity.keys()][0];
  const rows = byEntity.get(entity);
  const want = p.metric || (entity === sel.entity ? sel.metric : null);
  const row = rows.find((r) => r.metric === want && r.status === "ok") || rows.find((r) => r.metric === want)
    || rows.find((r) => r.metric === "revenue_yoy" && r.status === "ok") || rows.find((r) => r.status === "ok") || rows[0];
  const changed = !P || P.row !== row;
  sel = { entity, metric: row.metric, asof: p.asof || null, alert: p.alert || null };
  ctx.setParams("monitor", params());
  E.entity.value = entity;
  renderSide();
  if (changed) await load(row);
  else if (P.s) { setSlider(); renderTime(); }
}
function params() { return { entity: sel.entity, metric: sel.metric, asof: sel.asof, alert: sel.alert }; }

function renderSide() {
  const co = (meta.companies || []).find((x) => x.ticker === sel.entity);
  clear(E.enote, co ? [h("div", { class: "entity-note" }, h("b", null, co.name), co.sector ? ` · ${co.sector}` : "", co.notes ? h("div", null, co.notes) : null),
    co.exclusion_reason ? h("div", { class: "entity-note excl", style: "margin-top:6px" }, h("b", null, "Excluded metrics. "), co.exclusion_reason) : null] : null);
  clear(E.slist, byEntity.get(sel.entity).map((r) => h("button", { type: "button", role: "listitem", "aria-current": String(r.metric === sel.metric),
    disabled: r.status !== "ok" ? true : null, title: r.status !== "ok" ? r.status : r.label, onclick: () => choose(sel.entity, r.metric) },
  h("span", { class: "s1" }, meta.metrics?.[r.metric]?.label || r.label || r.metric),
  h("span", { class: "s2" }, h("span", { class: "num" }, `${r.freq} · n ${r.n}`),
    r.status !== "ok" ? h("span", null, r.status) : [
      r.n_meaningful ? labelBadge("economically_meaningful", `${r.n_meaningful} meaningful`) : null,
      r.n_anomaly ? labelBadge("statistical_anomaly", `${r.n_anomaly} anomaly`) : null,
      r.n_pending ? labelBadge("pending", `${r.n_pending} pending`) : null,
      !r.n_alerts ? h("span", null, "no alerts") : null]))));
}

async function load(row) {
  openEv.clear();
  const ok = row.status === "ok";
  E.tm.hidden = E.body.hidden = !ok;
  if (!ok) { P = { row, s: null }; clear(E.head, h("h2", null, row.label), h("p", { class: "warn" }, `Not monitored: ${row.status}.`)); return; }
  clear(E.head, h("p", { class: "muted" }, "Loading series…"));
  let s;
  try { s = await getJSON("monitor/" + row.file); } catch (err) { clear(E.head, h("div", { class: "error" }, `Could not load ${row.file}: ${err.message}`)); return; }
  if (sel.entity !== row.entity || sel.metric !== row.metric) return;    // superseded
  const dates = s.dates || [], known = s.known_at || [], T = dates.length;
  const vals = (s.observations || []).map((o) => (typeof o.value === "number" ? o.value : null));
  const hasValues = vals.some((v) => v != null);
  let shown = null, shownLabel = "";
  if (hasValues) { shown = vals; shownLabel = "observations"; }
  else if (Array.isArray(s.derived_values)) { shown = s.derived_values; shownLabel = "derived statistic"; }
  else if (s.model === "beta" && s.derived?.rolling_26w_beta) { shown = s.derived.rolling_26w_beta; shownLabel = "26-week rolling beta (descriptive)"; }
  else if (s.derived?.rolling_26w_corr) { shown = s.derived.rolling_26w_corr; shownLabel = "26-week rolling correlation (descriptive)"; }
  P = { row, s, T, dates, known, vals, hasValues, shown, shownLabel, withheld: !!s.values_withheld,
    positions: [...new Set(known)].sort(), alerts: s.alerts || [],
    cik: (meta.companies || []).find((x) => x.ticker === s.entity)?.cik, persistence: meta.frequencies?.[s.freq]?.persistence ?? 1 };
  renderStatic();
  setSlider();
  renderTime();
}

function setSlider() {
  const n = P.positions.length;
  E.range.max = Math.max(n - 1, 0);
  const i = sel.asof ? lastIndexWhere(P.positions, (d) => d <= sel.asof) : n - 1;
  E.range.value = Math.max(i, 0);
}
function onSlide() {
  if (!P || !P.s) return;
  const pos = +E.range.value, latest = pos >= P.positions.length - 1;
  sel.asof = latest ? null : P.positions[pos];
  ctx.setParams("monitor", params());
  renderTime();
}

function renderStatic() {
  const s = P.s, cur = s.current || {};
  clear(E.head,
    h("div", { class: "sh" }, h("h2", null, s.label || s.metric), h("span", { class: "muted" }, entityName(s.entity))),
    h("div", { class: "row small" }, dcBadge(s.data_class || "historical"), h("span", { class: "badge b-neutral" }, `licence: ${s.licence}`),
      h("span", { class: "num muted" }, `${s.freq} · ${s.unit} · model ${s.model} · n ${s.n} · ${P.dates[0] || ""} to ${P.dates[P.T - 1] || ""}`),
      h("span", { class: "num muted" }, `materiality ${num(s.materiality)} ${s.unit}${s.bad_direction ? ` · bad direction ${s.bad_direction}` : ""}`)),
    cur.as_of ? h("p", { class: "small muted" }, `Latest replayed state (as of ${cur.as_of}): current regime started ${cur.regime_start}, length ${cur.regime_length} obs, P(change in last ${s.online?.window ?? "w"} obs) = ${fix(cur.p_change_recent, 3)}. Historical replay; not a live signal.`) : null);
  // process estimate (uses all data)
  const pr = s.process || {}, on = s.online || {}, cu = s.cusum;
  const PROC = [["noise_model", "noise model"], ["n", "observations"], ["mean", "mean"], ["sd", "sd"], ["median", "median"], ["mad_sd", "MAD sd"],
    ["robust_noise_sd", "robust noise sd"], ["within_sd", "within-regime sd"], ["ar1_phi_within", "within-regime AR(1) φ"], ["ar1_phi_levels", "AR(1) φ of levels"],
    ["skew", "skew"], ["excess_kurtosis", "excess kurtosis"], ["within_excess_kurtosis", "within-regime excess kurtosis"], ["jarque_bera_p", "Jarque-Bera p"], ["ljung_box_p", "Ljung-Box p"]];
  const prior = on.prior ? Object.entries(on.prior).map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : num(v)}`).join(", ") : null;
  clear(E.proc,
    kvTable(PROC.filter(([k]) => pr[k] != null && !(P.withheld && LEVEL_KEYS.has(k))).map(([k, l]) => [l, typeof pr[k] === "number" && /_p$/.test(k) ? pval(pr[k]) : pr[k]])
      .concat(pr.acf ? [["ACF lags 1–" + pr.acf.length, pr.acf.map((v) => fix(v, 2)).join("  ")]] : [])),
    pr.notes?.length ? h("ul", { class: "small", style: "padding-left:16px;margin-top:6px" }, pr.notes.map((n) => h("li", null, n))) : null,
    pr.note ? h("p", { class: "note" }, pr.note) : null,
    h("h4", { style: "margin-top:10px" }, "Detector settings"),
    kvTable([["online model", on.model], ["expected regime length (1/hazard)", on.hazard_lambda], ["alarm window w", on.window], ["alarm threshold", on.threshold],
      prior ? ["prior", h("span", { class: "mono-wrap" }, prior)] : null, ["log evidence", on.log_evidence],
      cu ? ["self-starting CUSUM k, h", `${num(cu.k)}, ${num(cu.h)}`] : null]),
    h("p", { class: "note" }, "Process statistics use the whole series and the hindsight segmentation: they describe the noise, they are not point-in-time. Thresholds were calibrated on simulated i.i.d. data, so persistent or heavy-tailed noise fires more often than nominal."));
  clear(E.prov, (s.provenance || []).length ? h("div", { class: "stack" }, s.provenance.map((p) => h("div", { class: "small" },
    h("div", { class: "row" }, h("b", { class: "num" }, p.dataset), h("span", { class: "badge b-neutral" }, p.licence), h("span", { class: "muted" }, p.source)),
    h("div", { class: "muted" }, `retrieved ${p.retrieved_at || "–"} · sha256 `, h("span", { class: "num", title: p.sha256 }, (p.sha256 || "").slice(0, 12)), p.url ? [" · ", link(p.url, "source")] : null),
    p.time_semantics ? h("div", { class: "muted" }, `timing: ${p.time_semantics}`) : null)))
    : h("p", { class: "muted" }, "No provenance records in this file."),
  s.values_withheld ? h("p", { class: "note" }, s.values_withheld) : null,
  h("p", { class: "note num" }, `run ${s.run_id || "–"} · generated ${s.generated_at || "–"} · ${s.model_version || ""} · thresholds sha256 ${(s.thresholds_sha256 || "").slice(0, 12)}`));
}

function labelAt(a, D) { return a.decision_known_at && a.decision_known_at <= D ? a.classification?.label || "pending" : "pending"; }

function renderTime() {
  if (!P || !P.s) return;
  const s = P.s, pos = +E.range.value, D = P.positions[pos], latest = pos >= P.positions.length - 1;
  const k = lastIndexWhere(P.known, (d) => d <= D);
  const nKnown = P.known.filter((d) => d <= D).length;
  const late = range(k + 1).filter((i) => P.known[i] > D).length;
  const known = P.alerts.filter((a) => a.alarm_known_at <= D);
  const A = { D, k, latest, known, sel: pickAlert(known) };
  E.date.textContent = D || "–";
  clear(E.info, latest ? "Today’s replay: every published observation. " : `Replay as of ${D}: `,
    `period step ${k + 1} of ${P.T} · ${nKnown} observation(s) public · ${known.length} of ${P.alerts.length} alert(s) raised by then.`,
    late ? ` ${late} earlier-period observation(s) were first filed after this date (late or restated XBRL facts); the online statistics at this step include them, as the Python replay does.` : "");
  drawMain(A); drawProb(A); drawHeat(A); drawCusum(A); renderAlerts(A); renderBA(A);
  ctx.postHeight();
}
function pickAlert(known) {
  if (!known.length) return null;
  return known.find((a) => a.id === sel.alert) || known.reduce((b, a) => (a.alarm_known_at >= b.alarm_known_at ? a : b));
}

// ------------------------------------------------------------------ (a) the series
function drawMain(A) {
  const { s, dates, known, shown, T } = P, { D, k, latest } = A;
  chart(E.cMain, (t) => {
    const data = [], shapes = [], ann = [];
    const yAt = (i) => (shown && i >= 0 && shown[i] != null ? shown[i] : P.withheld ? 1 : null);
    if (shown) {
      const idx = range(T).filter((i) => known[i] <= D && shown[i] != null);
      data.push({ type: "scatter", x: idx.map((i) => dates[i]), y: idx.map((i) => shown[i]), name: P.shownLabel, mode: T > 160 ? "lines" : "lines+markers",
        line: { color: t.ink2, width: 1.2 }, marker: { size: 4.5, color: t.ink2 }, hovertemplate: "%{x}<br>%{y:.4g}<extra>" + P.shownLabel + "</extra>" });
    }
    const rm = s.online?.regime_mean;
    if (rm && k >= 0) data.push({ type: "scatter", x: dates.slice(0, k + 1), y: rm.slice(0, k + 1), name: "online regime mean (point in time)", mode: "lines",
      line: { color: t.online, width: 1.6 }, hovertemplate: "%{x}<br>online mean %{y:.4g}<extra></extra>" });
    const segs = s.hindsight?.segments;
    if (segs?.length && !P.withheld && P.hasValues) {
      const xs = segs.map((g) => g.start).concat(segs[segs.length - 1].end), ys = segs.map((g) => g.mean).concat(segs[segs.length - 1].mean);
      data.push({ type: "scatter", x: xs, y: ys, name: "hindsight segmentation (all data)", mode: "lines", line: { color: t.hind, width: 1.6, dash: "dash", shape: "hv" },
        hovertemplate: "%{x}<br>hindsight mean %{y:.4g}<extra></extra>" });
    } else if (P.withheld && s.hindsight?.fearnhead_map) {
      s.hindsight.fearnhead_map.forEach((c) => dates[c] && shapes.push(vline(dates[c], alpha(t.hind, 0.5), "dash", 1)));
    }
    if (!latest && s.replay?.length && P.hasValues) {
      const rp = s.replay[lastIndexWhere(s.replay, (r) => r.step <= k)];
      if (rp) {
        const b = [0, ...rp.map_changepoints.filter((c) => c > 0 && c <= rp.step), rp.step + 1], xs = [], ys = [];
        for (let j = 0; j + 1 < b.length; j++) {
          const seg = P.vals.slice(b[j], b[j + 1]).filter((v) => v != null);
          if (!seg.length) continue;
          xs.push(dates[b[j]]); ys.push(seg.reduce((a, v) => a + v, 0) / seg.length);
        }
        xs.push(dates[rp.step]); ys.push(ys[ys.length - 1]);
        data.push({ type: "scatter", x: xs, y: ys, name: `segmentation as known on ${D} (replay)`, mode: "lines", line: { color: t.replay, width: 2, dash: "dot", shape: "hv" },
          hovertemplate: "%{x}<br>replayed mean %{y:.4g}<extra></extra>" });
      } else ann.push(note(`replay segmentation starts after the ${s.replay[0].step}-observation burn-in`, t, 1, 1, { xanchor: "right" }));
    }
    const groups = {};
    for (const a of A.known) {
      const lab = labelAt(a, D), i = P.dates.indexOf(a.change_date), isSel = A.sel && a.id === A.sel.id;
      shapes.push(vline(a.change_date, alpha(t.label[lab], isSel ? 0.95 : 0.55), lab === "pending" ? "dot" : "solid", isSel ? 2 : 1));
      const g = (groups[lab] ||= { x: [], y: [], text: [] });
      g.x.push(a.change_date); g.y.push(yAt(i)); g.text.push(`${a.title}<br>change ${a.change_date} · alarm known ${a.alarm_known_at}<br>${lab === "pending" && a.decision_known_at && !latest ? "pending at that date" : lab.replace(/_/g, " ")}`);
    }
    for (const [lab, g] of Object.entries(groups)) data.push({ type: "scatter", x: g.x, y: g.y, text: g.text, mode: "markers", name: `alert: ${lab === "pending" && !latest ? "pending at that date" : lab.replace(/_/g, " ")}`,
      marker: { size: 9, symbol: "diamond", color: t.label[lab], line: { color: t.surface, width: 1.5 } }, hovertemplate: "%{text}<extra></extra>" });
    if (!latest) { shapes.push(vline(D, t.ink, "dash", 1.4)); ann.push({ x: D, y: 1, xref: "x", yref: "paper", text: `as known on ${D}`, showarrow: false, xanchor: "right", yanchor: "top", font: { size: 10.5, color: t.ink } }); }
    if (P.withheld) ann.push(note(s.values_withheld, t, 0, 0.5, { yanchor: "middle", font: { size: 11.5, color: t.ink2 } }));
    return { height: 330, data, layout: { shapes, annotations: ann, margin: { t: 54 },
      xaxis: { type: "date", range: [dates[0], dates[T - 1]] }, yaxis: P.withheld ? { visible: false, range: [0, 1.2] } : { title: { text: s.unit } } } };
  });
  clear(E.mainNote, P.withheld ? "Third-party values are withheld; the chart shows only when alerts and hindsight change points occurred. "
    : P.shown && !P.hasValues ? `The detector works on the bivariate weekly returns; the ${P.shownLabel} is drawn for orientation only. ` : "",
  "Diamonds and vertical lines mark the estimated first period of each new regime for alerts raised by the selected date, coloured by their classification at that date.",
  P.s.hindsight?.segments?.length && P.hasValues && !P.withheld ? " The dashed violet step line is the hindsight segmentation computed with all data." : "",
  P.s.replay?.length && P.hasValues ? " When replaying a past date, the dotted orange step line is the segmentation the data published by then supported." : "");
}

// ------------------------------------------------------------------ (c) change probability
function drawProb(A) {
  const { s, dates } = P, on = s.online || {}, { k, D, latest } = A;
  E.probNote.textContent = "Line: BOCPD probability that a new regime began within the alarm window, using only data published by then; an alarm needs it above the calibrated threshold. " +
    (s.hindsight?.fearnhead_cp_prob ? "Bars: Fearnhead’s posterior probability of a change at each period using all data (hindsight)." : "No hindsight bars: the exact Fearnhead posterior is not computed for a series this long (the hindsight segmentation uses PELT).");
  chart(E.cProb, (t) => {
    const data = [];
    const fh = s.hindsight?.fearnhead_cp_prob;
    const gaps = dates.slice(1).map((d, i) => Date.parse(d) - Date.parse(dates[i])).sort((a, b) => a - b);
    const width = 0.8 * (gaps[Math.floor(gaps.length / 2)] || 864e5);     // explicit: two period ends one day apart would shrink every bar
    if (fh) data.push({ type: "bar", x: dates, y: fh, width, name: "P(change at t | all data) – hindsight", marker: { color: alpha(t.hind, 0.55) }, hovertemplate: "%{x}<br>hindsight P = %{y:.3f}<extra></extra>" });
    if (on.recent_prob) data.push({ type: "scatter", mode: "lines", x: dates.slice(0, k + 1), y: on.recent_prob.slice(0, k + 1), name: `P(new regime in last ${on.window} obs) – online`, line: { color: t.online, width: 1.5 }, hovertemplate: "%{x}<br>online P = %{y:.3f}<extra></extra>" });
    if (on.cp_prob) data.push({ type: "scatter", mode: "lines", x: dates.slice(0, k + 1), y: on.cp_prob.slice(0, k + 1), name: "P(r_t = 0) – online", line: { color: t.online, width: 1, dash: "dot" }, visible: "legendonly" });
    const shapes = on.threshold != null ? [hline(on.threshold, t.alarm, "dash")] : [];
    if (!latest) shapes.push(vline(D, t.ink, "dash", 1.2));
    return { height: 260, data, layout: { shapes, margin: { t: 48 }, xaxis: { type: "date", range: [dates[0], dates[dates.length - 1]] }, yaxis: { range: [0, 1.02], title: { text: "probability" } },
      annotations: on.threshold != null ? [{ x: 1, xref: "paper", y: on.threshold, yref: "y", text: `threshold ${fix(on.threshold, 3)}`, showarrow: false, xanchor: "right", yanchor: "bottom", font: { size: 10, color: t.muted } }] : [] } };
  });
}

// ------------------------------------------------------------------ (d) run-length posterior
function drawHeat(A) {
  const rl = P.s.online?.run_length_posterior;
  if (!rl || !rl.length) { clear(E.heatBox, h("p", { class: "muted small" }, P.s.online ? "The run-length posterior is stored for series of up to 400 observations; this one is longer." : "No online statistics for this series.")); return; }
  if (!E.heatBox.contains(E.cHeat)) clear(E.heatBox, E.cHeat, h("p", { class: "note" }, "Colour: posterior probability of each run length (observations since the current regime began), using data known at each step; the top row collects run lengths at or beyond the stored maximum. Line: the most likely run length. A change appears as mass dropping to zero."));
  const { dates } = P, { k, D, latest } = A, R = rl[0].length, kk = Math.max(k, 0);
  chart(E.cHeat, (t) => ({ height: 260, data: [
    { type: "heatmap", x: dates.slice(0, kk + 1), y: range(R), z: range(R, (r) => range(kk + 1, (j) => rl[j][r])), colorscale: seqScale(t), zmin: 0, zmax: 1, showscale: false, name: "posterior",
      hovertemplate: "%{x}<br>run length %{y}<br>P = %{z:.3f}<extra></extra>" },
    { type: "scatter", mode: "lines", x: dates.slice(0, kk + 1), y: (P.s.online.map_run_length || []).slice(0, kk + 1).map((v) => (v == null ? null : Math.min(v, R - 1))), name: "MAP run length", line: { color: t.s[7], width: 1.3 }, hovertemplate: "%{x}<br>MAP run length %{y}<extra></extra>" }],
  layout: { margin: { t: 30 }, xaxis: { type: "date", range: [dates[0], dates[dates.length - 1]] }, yaxis: { title: { text: "run length (obs)" }, range: [-0.5, R - 0.5] },
    shapes: latest ? [] : [vline(D, t.ink, "dash", 1.2)] } }));
}

// ------------------------------------------------------------------ (e) self-starting CUSUM
function drawCusum(A) {
  const cu = P.s.cusum;
  if (!cu) { clear(E.cusumBox, h("p", { class: "muted small" }, "No CUSUM cross-check for this series (pair models such as correlation and beta are tracked by BOCPD only).")); return; }
  if (!E.cusumBox.contains(E.cCusum)) clear(E.cusumBox, E.cCusum, h("p", { class: "note" }, `${cu.note || "Self-starting CUSUM"}: Hawkins’ recursive residuals standardise each observation with the mean and sd of the regime so far, then a two-sided CUSUM (k = ${num(cu.k)}) alarms at h = ${num(cu.h)}. Point in time by construction.`));
  const { dates } = P, { k, D, latest } = A;
  const al = (cu.alarms || []).filter((i) => i <= k);
  chart(E.cCusum, (t) => ({ height: 220, data: [
    { type: "scatter", mode: "lines", x: dates.slice(0, k + 1), y: cu.statistic.slice(0, k + 1), name: "CUSUM statistic", line: { color: t.s[1], width: 1.4 }, hovertemplate: "%{x}<br>%{y:.3f}<extra></extra>" },
    { type: "scatter", mode: "markers", x: al.map((i) => dates[i]), y: al.map((i) => cu.statistic[i]), name: "CUSUM alarm", marker: { color: t.alarm, size: 8, symbol: "triangle-up", line: { color: t.surface, width: 1 } }, hovertemplate: "%{x}<br>alarm<extra></extra>" }],
  layout: { margin: { t: 30 }, xaxis: { type: "date", range: [dates[0], dates[dates.length - 1]] }, yaxis: { title: { text: "statistic" }, rangemode: "tozero" },
    shapes: [hline(cu.h, t.alarm, "dash"), ...(latest ? [] : [vline(D, t.ink, "dash", 1.2)])] } }));
}

// ------------------------------------------------------------------ (f) alerts with evidence
function renderAlerts(A) {
  const { D, latest } = A, list = A.known.slice().sort((a, b) => b.alarm_known_at.localeCompare(a.alarm_known_at) || b.change_date.localeCompare(a.change_date));
  if (!P.alerts.length) { clear(E.alerts, h("p", { class: "muted" }, "No alerts for this series.")); return; }
  if (!list.length) { clear(E.alerts, h("p", { class: "muted" }, `No alert had been raised by ${D}.`)); return; }
  const unit = P.s.unit === "%" ? "pp" : P.s.unit;
  const rows = [];
  for (const a of list) {
    const lab = labelAt(a, D), c = a.comparison || {}, isSel = A.sel && a.id === A.sel.id;
    const ci = c.ci ? ` [${num(c.ci[0], 3)}, ${num(c.ci[1], 3)}]` : "";
    const dec = !a.decision_known_at ? "not decided yet" : a.decision_known_at <= D ? `decided ${a.decision_known_at}` : "decided after this date";
    const tr = h("tr", { class: isSel ? "sel" : null },
      h("td", { class: "num", style: "text-align:left" }, h("b", null, a.change_date),
        h("div", null, "alarm ", h("button", { class: "linkbtn", type: "button", title: "Replay as of this date", onclick: () => jump(a.alarm_known_at, a.id) }, a.alarm_known_at)), h("div", { class: "muted" }, dec)),
      h("td", { class: "t" }, labelBadge(lab, lab === "pending" && a.decision_known_at && !latest ? "pending at that date" : null)),
      h("td", { class: "t", style: "min-width:200px" }, h("button", { class: "linkbtn", type: "button", style: "text-align:left;text-decoration:none;color:inherit", onclick: () => pick(a.id) }, a.title),
        h("div", { class: "num muted" }, `${sg(a.classification?.magnitude)}${ci} ${unit}`)),
      h("td", null, h("button", { class: "linkbtn", type: "button", "aria-expanded": String(openEv.has(a.id)), onclick: () => { openEv.has(a.id) ? openEv.delete(a.id) : openEv.add(a.id); renderAlerts(A); ctx.postHeight(); } }, openEv.has(a.id) ? "Hide" : "Evidence")));
    rows.push(tr);
    if (openEv.has(a.id)) rows.push(h("tr", { class: "detail" }, h("td", { colspan: 4 },
      !latest && (!a.decision_known_at || a.decision_known_at > D) ? h("p", { class: "note", style: "margin:0 0 8px" }, dcBadge("hindsight"), ` This evidence was recorded at the decision date (${a.decision_known_at || "not reached"}), after ${D}; it includes later observations.`) : null,
      evidence(a))));
  }
  clear(E.alerts, h("div", { class: "tbl-wrap" }, h("table", { class: "tbl" },
    h("thead", null, h("tr", null, ["Change · alarm known", "Label", "Alert · magnitude [90% CI]", ""].map((c, j) => h("th", { class: j < 3 ? "t" : null, scope: "col" }, c)))),
    h("tbody", null, rows))),
  h("p", { class: "note" }, "Change: estimated first period of the new regime. Alarm: publication date of the observation that triggered it (click to replay the series as of that date). Decided: when enough later data had been published to classify the change; until then the label is pending. Click a title to show it in the before/after panel."));
}
function pick(id) { sel.alert = id; ctx.setParams("monitor", params()); renderTime(); }
function jump(date, id) {
  sel.alert = id; sel.asof = date;
  setSlider(); ctx.setParams("monitor", params()); renderTime();
  E.tm.scrollIntoView({ block: "nearest", behavior: "smooth" });
}
function linkify(text, cik) {
  const out = [], re = /\b(\d{10}-\d{2}-\d{6})\b/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    out.push(text.slice(last, m.index));
    out.push(cik ? link(`https://www.sec.gov/Archives/edgar/data/${cik}/${m[1].replace(/-/g, "")}/`, m[1]) : m[1]);
    last = m.index + m[1].length;
  }
  out.push(text.slice(last));
  return out;
}
function filing(f) {
  if (!f) return "";
  return Object.entries(f).filter(([, v]) => v != null && v !== "").map(([k, v], i) => h("span", null, i ? " · " : "", h("span", { class: "muted" }, k.replace(/_/g, " ") + " "),
    typeof v === "number" ? (Math.abs(v) >= 1e5 ? Math.round(v).toLocaleString("en-US") : num(v)) : linkify(String(v), P.cik)));
}
function evidence(a) {
  const ev = a.evidence || {}, d = ev.detector || {}, lr = ev.likelihood_ratio_test, cl = a.classification || {};
  const near = (d.cusum_alarm_nearby || []).map((i) => P.dates[i] || i).join(", ");
  return h("div", { class: "stack" }, h("div", { class: "evid" },
    h("div", null, h("h4", null, "Classification"), kvTable([["assessment", `${cl.assessment || "–"} (${cl.direction || "–"})`], ["magnitude", cl.magnitude], ["materiality", cl.materiality],
      ["persistent", cl.persistent], ["robust (medians agree)", cl.robust], ["reverted", cl.reverted], ["delay (obs)", a.delay_obs]]),
    cl.reasons?.length ? h("ul", null, cl.reasons.map((r) => h("li", null, r))) : h("p", { class: "note" }, "All criteria met when decided.")),
    h("div", null, h("h4", null, "Detector at the alarm"), kvTable([["BOCPD P(new regime in window)", d.bocpd_recent_prob], ["threshold", d.bocpd_threshold], ["MAP run length", d.bocpd_map_run_length],
      ["P(regime began at the change date)", d.lagged_cp_prob], d.cusum_alarm_nearby ? ["CUSUM alarms nearby", near || "none"] : null])),
    lr ? h("div", null, h("h4", null, "Likelihood-ratio test, local window"), kvTable([["window", `${lr.window?.[0]} to ${lr.window?.[1]}`], ["2 log Λ (max over τ)", lr.statistic], ["Monte Carlo p-value", pval(lr.p_value)], ["most likely τ", lr.tau]]),
      h("p", { class: "note" }, "The window ends at the decision date, so it includes data published after the alarm.")) : null,
    ev.hindsight_cp_prob_pm1 != null ? h("div", null, h("h4", null, "Hindsight"), kvTable([["P(change within ±1 obs | all data)", ev.hindsight_cp_prob_pm1]]), h("p", { class: "note" }, dcBadge("hindsight"), " Fearnhead posterior using every observation, including later ones.")) : null),
  ev.observations?.length ? h("div", null, h("h4", null, "Observations around the change"), dataTable(["Period", "Value", "Known at", "Regime", "Filing"],
    ev.observations.map((o) => [h("span", { class: "num" }, o.date), o.value, h("span", { class: "num" }, o.known_at), o.regime, h("span", { class: "small" }, filing(o.filing))]), { text: ["Regime", "Filing"] }))
    : h("p", { class: "note" }, P.hasValues ? "" : "Observations are not published for this series (third-party inputs)."));
}

// ------------------------------------------------------------------ (g) before vs after
function renderBA(A) {
  const a = A.sel;
  if (!a) { clear(E.ba, h("p", { class: "muted" }, "No alert to compare at this date.")); return; }
  const c = a.comparison || {}, lab = labelAt(a, A.D), unit = P.s.unit;
  const head = h("div", { class: "row", style: "margin-bottom:6px" }, labelBadge(lab), h("span", { class: "small" }, a.title));
  const later = !a.decision_known_at || a.decision_known_at > A.D;
  const warn = later ? h("p", { class: "note" }, dcBadge("hindsight"), ` The comparison uses observations up to the decision date (${a.decision_known_at || "not reached yet"}), later than the selected date.`) : null;
  if (c.stat || typeof c.before !== "object") {
    clear(E.ba, head, kvTable([["statistic", c.stat || "–"], ["before", c.before], ["after", c.after], ["change", c.change], c.ci ? ["90% interval", `${num(c.ci[0], 3)} to ${num(c.ci[1], 3)}`] : null,
      c.p_value != null ? ["p-value", pval(c.p_value)] : null, ["n before / after", `${c.n_before ?? "–"} / ${c.n_after ?? "–"}`]]), warn);
    return;
  }
  const st = ["n", "mean", "median", "sd", "min", "max"];
  const tbl = P.withheld ? null : dataTable(["", "before", "after"], st.map((k) => [k, c.before?.[k], c.after?.[k]]), { text: [""] });
  const stats = kvTable([["change (after − before)", `${sg(c.change)} ${unit === "%" ? "pp" : unit}`], c.ci ? [`${Math.round(100 * (c.level || 0.9))}% interval`, `${num(c.ci[0], 3)} to ${num(c.ci[1], 3)}`] : null,
    ["effect size (noise sd)", c.effect_size_noise_sd], c.welch_p != null ? ["Welch t-test p", pval(c.welch_p)] : null,
    c.mann_whitney_p != null ? ["Mann-Whitney p", pval(c.mann_whitney_p)] : null, c.levene_p != null ? ["Levene (variance) p", pval(c.levene_p)] : null]);
  let vb = null, va = null, partial = false;
  if (P.hasValues) {
    const i = P.dates.indexOf(a.change_date), ai = P.dates.indexOf(a.alarm_date), j = P.alerts.indexOf(a);
    const prev = j > 0 ? P.dates.indexOf(P.alerts[j - 1].change_date) : 0;
    const tEval = Math.min(Math.max(ai, i + P.persistence - 1), P.T - 1);
    vb = P.vals.slice(Math.max(prev, 0), i); va = P.vals.slice(i, tEval + 1);
    if (vb.length !== c.n_before || va.length !== c.n_after) {      // fall back to the evidence window
      const obs = a.evidence?.observations || [];
      vb = obs.filter((o) => o.regime === "before").map((o) => o.value); va = obs.filter((o) => o.regime === "after").map((o) => o.value); partial = true;
    }
  }
  const box = h("div", { class: "chart" });
  clear(E.ba, head, h("div", { class: "g2" }, h("div", { class: "stack" }, tbl || h("p", { class: "note" }, "Level statistics are withheld for third-party series."), stats),
    vb ? h("div", null, box, h("p", { class: "note" }, partial ? "Points: the observations shown in the evidence window only." : "Points: every observation in the two regimes compared (before = since the previous change).")) : null), warn);
  if (vb) chart(box, (t) => ({ height: 230, data: [
    { type: "box", name: `before (n ${vb.length})`, y: vb, boxpoints: "all", jitter: 0.5, pointpos: 0, boxmean: true, marker: { size: 5, color: t.ink2 }, line: { color: t.ink2, width: 1 }, fillcolor: alpha(t.muted, 0.08), hovertemplate: "%{y:.4g}<extra>before</extra>" },
    { type: "box", name: `after (n ${va.length})`, y: va, boxpoints: "all", jitter: 0.5, pointpos: 0, boxmean: true, marker: { size: 5, color: t.online }, line: { color: t.online, width: 1 }, fillcolor: alpha(t.online, 0.08), hovertemplate: "%{y:.4g}<extra>after</extra>" }],
  layout: { showlegend: false, margin: { t: 10 }, yaxis: { title: { text: unit } } } }));
}

export function show() { /* charts are redrawn by the router on activation */ }
