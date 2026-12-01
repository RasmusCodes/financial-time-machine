// Data & API: provenance, licence policy, data classes, calibration, file outputs, REST endpoints, downloads.
import { h, clear, num, link, dcBadge, dataTable, dataURL, repoFile, REPO } from "../lib/util.js";

export function mount(panel, ctx) {
  const { meta, index, experiments } = ctx;
  const prov = meta.provenance || [];
  const byLic = prov.reduce((m, p) => ((m[p.licence] = (m[p.licence] || 0) + 1), m), {});
  const cal = Object.entries(meta.calibration || {});
  const thr = meta.thresholds || {}, freqs = meta.frequencies || {};
  const code = (s) => h("code", { class: "num" }, s);
  const files = [["results/monitor/index.json", "ftm.monitor-index/1", "one row per monitored series: alert counts by label, current regime, latest alert"],
    ["results/monitor/series/<entity>__<metric>.json", "monitor-series.schema.json", "full monitor output with alerts (alert.schema.json)"],
    ["results/monitor/alerts.csv / .json", "flat", "every alert: entity, metric, dates, label, magnitude, title"],
    ["results/experiments/<ID>/result.json", "experiment.schema.json", "settings, seeds, code commit and source hash, verdicts, metrics, table hashes"],
    ["results/experiments/<ID>/*.csv", "per table", "experiment tables"], ["results/calibration/monitor_thresholds.json", "ftm.calibration/1", "alarm thresholds and the ARL0 they achieve on simulated data"],
    ["project.json, rts.yaml", "–", "project metadata and the quant-terminal manifest"]];
  const rest = [["GET", "/health", "–", "status, versions, whether monitor results exist"], ["GET", "/meta", "–", "project.json"], ["GET", "/series", "–", "monitor index"],
    ["GET", "/series/{entity}/{metric}", "–", "one monitor result"], ["GET", "/alerts", "entity, metric, label", "filtered alerts"], ["GET", "/experiments", "–", "experiment summaries and verdicts"],
    ["POST", "/detect", '{"values": [...], "detector": "bocpd" | "cusum" | "self_starting_cusum" | "page_hinkley" | "pelt", "params": {...}}', "statistic path, alarms, change locations"],
    ["POST", "/monitor", '{"values", "dates", "known_at", "freq", "materiality"}', "a full monitor result"], ["POST", "/upload", "multipart CSV; query freq, model, materiality", "monitor results for each series in the file"]];
  const dl = [["meta.json", "companies, metric registry, frequencies, thresholds, calibration, provenance"], ["monitor/index.json", "series index"], ["monitor/alerts.csv", "every alert (flat)"], ["experiments.json", "all experiment results in this export"]];
  clear(panel, h("div", { class: "stack" },
    h("p", { class: "lead" }, "Every number in this terminal is read at run time from the files below, produced by the Python package (", code("ftm export-web"), "). Each record keeps the dataset id, publisher, retrieval time and SHA-256 of the raw download."),
    h("div", { class: "g2" },
      h("section", { class: "card" }, h("h3", null, "Licence policy"), h("ul", { class: "small", style: "padding-left:16px;margin-top:6px" },
        h("li", null, h("b", null, "Public domain"), ` (${byLic["public-domain"] || 0} datasets: SEC EDGAR, Census, BLS, Treasury, Federal Reserve): observations are published in full, with accession numbers for SEC values.`),
        h("li", null, h("b", null, "Third-party prices"), ` (${byLic["vendor-derived-only"] || 0} datasets, Yahoo Finance and Moody’s via FRED): only derived statistics are published – realised volatility, abnormal volume, rolling correlations and betas – never the prices.`),
        h("li", null, h("b", null, "Moody’s Baa spread"), ": detector outputs only (change probabilities, alerts); the level series is not shown.")),
      h("p", { class: "note" }, "Uploads in the Detector lab are parsed in your browser and never leave it.")),
      h("section", { class: "card" }, h("h3", null, "Data classes"), h("div", { class: "legend-list", style: "margin-top:6px" },
        Object.entries(meta.data_classes || {}).map(([k, v]) => h("div", null, dcBadge(k), " ", v)),
        h("div", null, dcBadge("hindsight"), " uses observations after the date in question; shown for comparison only")))),
    h("section", { class: "card" }, h("div", { class: "card-h" }, h("h3", null, "Provenance"), h("span", { class: "muted small" }, `${prov.length} datasets · export ${meta.generated_at || ""}`)),
      dataTable(["Dataset", "Source", "Licence", "Retrieved", "SHA-256", "Timing (known_at)"], prov.map((p) => [h("span", { class: "num" }, p.dataset), p.url ? link(p.url, p.source) : p.source,
        p.licence, h("span", { class: "num" }, (p.retrieved_at || "").replace("T", " ").replace("Z", "")), h("span", { class: "num", title: p.sha256 || "" }, (p.sha256 || "").slice(0, 12)), p.time_semantics || ""]),
      { text: ["Dataset", "Source", "Licence", "Timing (known_at)"], tall: true })),
    h("div", { class: "g2" },
      h("section", { class: "card" }, h("h3", null, "Calibration of the monitor thresholds"), dataTable(["Setting", "ARL0 target", "achieved", "path length", "burn-in", "window w", "regime length"],
        cal.map(([k, c]) => [k, c.arl0_target, c.arl0_achieved_on_calibration_paths, c.path_length, c.burn_in, c.window, c.expected_regime]), { text: ["Setting"] }),
      h("p", { class: "note" }, "Thresholds are set on simulated i.i.d. no-change paths so that false alarms arrive at the target ARL0; real series with persistent or heavy-tailed noise alarm more often (see each series’ process estimate).")),
      h("section", { class: "card" }, h("h3", null, "Frequencies and thresholds"), dataTable(["Frequency", "regime length", "window", "ARL0", "persistence", "burn-in", "thresholds"],
        Object.entries(freqs).map(([f, c]) => [f, c.expected_regime, c.window, c.arl0, c.persistence, c.burn_in, Object.entries(thr[f] || {}).map(([k, v]) => `${k} ${num(v)}`).join(", ")]), { text: ["Frequency", "thresholds"] }))),
    h("section", { class: "card" }, h("h3", null, "Downloads (this export)"), h("ul", { class: "small", style: "padding-left:16px;margin-top:6px" },
      dl.map(([f, d]) => h("li", null, link(dataURL(f), f), ` – ${d}`)),
      experiments.map((e) => h("li", null, h("b", { class: "num" }, e.experiment_id), " ", dcBadge(e.data_class), " ", link(dataURL(`downloads/${e.experiment_id}__result.json`), "result.json"),
        Object.keys(e.tables || {}).map((t) => [" · ", link(dataURL(`downloads/${e.experiment_id}__${t}.csv`), `${t}.csv`)])))),
    h("p", { class: "note" }, `Monitor run ${index.run_id || "–"}, generated ${index.generated_at || "–"}, thresholds sha256 ${(index.thresholds_sha256 || "").slice(0, 12)}.`)),
    h("section", { class: "card" }, h("h3", null, "Files written by the Python package"), dataTable(["Path", "Schema", "Content"], files.map((r) => [code(r[0]), r[1], r[2]]), { text: ["Path", "Schema", "Content"] })),
    h("section", { class: "card" }, h("h3", null, "REST service"), h("p", { class: "small" }, code("ftm serve --port 8830"), " runs a FastAPI service (interactive docs at ", code("/docs"), "):"),
      dataTable(["Method", "Path", "Body / query", "Returns"], rest.map((r) => [r[0], code(r[1]), h("span", { class: "mono-wrap" }, r[2]), r[3]]), { text: ["Method", "Path", "Body / query", "Returns"] }),
      h("p", { class: "note" }, "CSV for uploads: long ", code("date,value[,series][,entity][,known_at]"), " or wide ", code("date,<series 1>,<series 2>,..."), "; ", code("date"), " is the period the value describes, ", code("known_at"),
        " when it became public (defaults to the date, with a warning). Python: ", code("from ftm.upload import monitor_values, monitor_csv"), ". Command line: ", code("ftm detect my.csv --freq quarterly --materiality 2"), "."),
      h("p", { class: "note" }, link(repoFile("docs/API.md"), "docs/API.md"), " · ", link(repoFile("docs/DATA.md"), "docs/DATA.md"), " · ", link(REPO + "/tree/main/schemas", "schemas")))));
}
