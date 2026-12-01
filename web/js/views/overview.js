// Overview: what the system does, counts, pre-registered hypothesis verdicts, latest meaningful alerts, data classes.
import { h, clear, num, labelBadge, verdictBadge, dcBadge, link, repoFile, REPO, dataTable } from "../lib/util.js";

export async function mount(panel, ctx) {
  const { meta, index, experiments } = ctx;
  const series = index.series || [], ok = series.filter((s) => s.status === "ok");
  const sum = (k) => ok.reduce((a, s) => a + (+s[k] || 0), 0);
  const tickers = (meta.companies || []).map((c) => c.ticker);
  const verdicts = experiments.flatMap((e) => (e.verdicts || []).map((v) => ({ ...v, e, ph: /post.?hoc/i.test(`${v.id} ${v.statement}`) })));
  const registered = verdicts.filter((v) => !v.ph);
  const supported = registered.filter((v) => String(v.result).toLowerCase() === "supported").length;

  const stats = h("div", { class: "stats" },
    [[ok.length, `series monitored (of ${series.length})`], [new Set(ok.map((s) => s.entity)).size, "entities"],
      [tickers.length, "companies"], [sum("n_alerts"), "alerts replayed"], [sum("n_meaningful"), "economically meaningful"],
      [sum("n_anomaly"), "statistical anomalies"], [sum("n_pending"), "pending (too recent)"],
      [registered.length ? `${supported}/${registered.length}` : "–", "pre-registered hypotheses supported"]]
      .map(([v, l]) => h("div", { class: "stat" }, h("b", null, typeof v === "number" ? num(v) : v), h("span", null, l))));

  const hyps = verdicts.length
    ? h("div", { class: "hyps" }, verdicts.map((v) => h("div", { class: "hyp" },
      h("div", { class: "row" }, h("b", { class: "num" }, v.id), verdictBadge(v.result), dcBadge(v.e.data_class), v.ph ? h("span", { class: "badge b-neutral", title: "exploratory check added after the pre-registration (Amendment 1)" }, "post hoc") : null, h("span", { class: "spacer" }),
        h("button", { class: "linkbtn small", type: "button", onclick: () => ctx.go("experiments", { exp: v.e.experiment_id }) }, v.e.experiment_id)),
      h("p", null, v.statement), v.evidence ? h("div", { class: "ev" }, v.evidence) : null)))
    : h("p", { class: "muted" }, "No hypothesis verdicts in this export yet.");

  const latest = h("div", null, h("p", { class: "muted small" }, "Loading alerts…"));
  const legend = h("div", { class: "legend-list" },
    Object.entries(meta.data_classes || {}).filter(([k]) => k !== "live").map(([k, v]) => h("div", null, dcBadge(k), " ", v)),
    h("div", null, dcBadge("hindsight"), " uses observations after the date in question (Fearnhead posterior, PELT, the before/after comparison); shown for comparison only"));

  clear(panel, h("div", { class: "stack" },
    h("p", { class: "lead" }, "The Financial Time Machine detects structural change – shifts in level, volatility, correlation or beta – in company fundamentals from SEC filings, industry orders and prices, and market series, and replays every detection as of the date the data became public. Each alert is classified when enough data had arrived, carries its evidence and is set against the hindsight segmentation that uses all data, so what was knowable at the time stays separate from what only became clear later."),
    stats,
    h("section", { class: "card" }, h("div", { class: "card-h" }, h("h3", null, "Pre-registered hypotheses"), h("span", { class: "muted small" }, `${experiments.length} experiment(s) in this export`)), hyps),
    h("section", { class: "card" }, h("div", { class: "card-h" }, h("h3", null, "Latest economically meaningful alerts"), dcBadge("historical")), latest),
    h("section", { class: "card" }, h("div", { class: "card-h" }, h("h3", null, "Data classes")), legend,
      h("p", { class: "note" }, h("b", null, "Nothing here is a live signal. "), "No result in this terminal is investment advice or a claim of a trading edge."),
      h("hr", { class: "hr" }),
      h("div", { class: "row small" }, link(REPO, "Repository on GitHub"), link(repoFile("docs/tutorial/README.md"), "Mathematical tutorial"),
        link(repoFile("docs/REPORT.md"), "Report"), link(repoFile("docs/PREREGISTRATION.md"), "Pre-registration")))));

  const rows = await ctx.alerts;
  let list;
  if (rows && rows.length) {
    list = rows.filter((r) => r.label === "economically_meaningful" && tickers.includes(r.entity))
      .sort((a, b) => (b.decision_known_at || "").localeCompare(a.decision_known_at || "")).slice(0, 12);
  } else {     // fallback: the index only carries the latest alert per series (no label)
    list = ok.filter((s) => s.latest_alert && tickers.includes(s.entity) && s.n_meaningful > 0)
      .map((s) => ({ entity: s.entity, metric: s.metric, decision_known_at: s.latest_alert_date, title: s.latest_alert, change_date: s.latest_alert_date }))
      .sort((a, b) => b.decision_known_at.localeCompare(a.decision_known_at)).slice(0, 12);
  }
  const mlabel = (m) => (meta.metrics?.[m]?.label || m);
  clear(latest, list.length ? dataTable(["Decided", "Company", "Metric", "Alert", ""], list.map((r) => [
    h("span", { class: "num" }, r.decision_known_at || "–"), r.entity, mlabel(r.metric), r.title,
    h("button", { class: "linkbtn small", type: "button", onclick: () => ctx.go("monitor", { entity: r.entity, metric: r.metric, alert: `${r.entity}:${r.metric}:${r.change_date}` }) }, "open")]),
  { text: ["Company", "Metric", "Alert", ""] }) : h("p", { class: "muted" }, "No economically meaningful alerts in this export."),
  h("p", { class: "note" }, "Sorted by the date the classification became possible (the decision date), across the companies in the universe. ", labelBadge("economically_meaningful"), " = when decided, the change in means is at least the metric's materiality threshold, the medians moved the same way by at least half of it, and the latest observations had not reverted."));
}
