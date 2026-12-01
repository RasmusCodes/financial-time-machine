"""Write docs/REPORT.md from results/ (tables generated; interpretation in NARRATIVE below, checked against them).

    python scripts/write_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import report_tables as T  # noqa: E402
from ftm.evaluation import wilson_ci  # noqa: E402

NARRATIVE = json.loads((ROOT / "scripts" / "report_narrative.json").read_text(encoding="utf-8")) \
    if (ROOT / "scripts" / "report_narrative.json").exists() else {}


def n(key, default=""):
    return NARRATIVE.get(key, default)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def main():
    sc = T.scorecard()
    r1 = T.res("R1-fundamental-alerts")
    r2 = T.res("R2-spy-volatility")
    r3 = T.res("R3-stock-bond-correlation")
    pv = {}
    for r in (r1, r2, r3):
        if r:
            if r["experiment_id"].startswith("R1"):
                pv.update(r["metrics"]["p_values"])
            elif r["experiment_id"].startswith("R2"):
                pv["H15"] = r["metrics"]["dm_bocpd_vs_ewma"]["p_less"]
                pv["H16"] = r["metrics"]["p_H16"]
            else:
                pv["H17"] = r["metrics"]["dm_vs_rolling"]["p_greater"]
    hp = holm(pv) if pv else {}
    ptab = pd.DataFrame([{"Hypothesis": k, "p (raw)": v, "p (Holm, 5 tests)": hp[k]} for k, v in sorted(pv.items())])
    idx = json.loads((T.MON / "index.json").read_text(encoding="utf-8"))
    by_fam, recent = T.monitor_summary()
    parts = []
    parts.append("# Financial Time Machine - research report\n")
    parts.append(f"*Generated {pd.Timestamp.today():%Y-%m-%d} from `results/` by `scripts/write_report.py`. Every number in the "
                 "tables is read from the result files; the interpretation was written after reading them. Data classes: "
                 "**synthetic** (simulated, known truth), **historical** (real data replayed point in time), **backtest** "
                 "(historical simulation of a trading rule with costs). Nothing here is a live signal or investment advice.*\n")
    parts.append("## Summary\n")
    parts.append(n("summary"))
    parts.append("\n## 1. What was built\n")
    parts.append(n("built", STATIC_BUILT))
    parts.append("\n## 2. Pre-registration scorecard\n")
    parts.append("Hypotheses were fixed in `docs/PREREGISTRATION.md` (commit 8c7542f) before any experiment ran; Amendment 1 "
                 "(commit b8b7c4a) added a post-hoc BOCPD configuration after a smoke test, before the full runs. Post-hoc rows "
                 "are exploratory.\n")
    parts.append(T.md(sc[["Hypothesis", "Experiment", "Data", "Result", "Evidence"]]) if not sc.empty else "_(no results)_")
    if not ptab.empty:
        parts.append("\nReal-data p-values, raw and Holm-adjusted across the five registered tests:\n")
        parts.append(T.md(ptab, {"p (raw)": "{:.2g}", "p (Holm, 5 tests)": "{:.2g}"}))
    parts.append("\n## 3. Synthetic experiments (known truth)\n")
    parts.append("### E2 - detection delay at a matched false-alarm rate\n")
    parts.append("Mean steady-state detection delay in observations (share of changes detected within 400 observations), "
                 "change at t = 250, ARL0 = 500 for every detector (thresholds calibrated on separate simulated paths; the "
                 "last column is the ARL0 measured on fresh paths).\n")
    parts.append(T.md(T.e2_table()))
    parts.append("\n![E2 delays](figures/report_e2_delays.png)\n")
    parts.append(n("e2"))
    parts.append("\n### E1 - operating characteristics\n")
    parts.append(n("e1", "The full ARL0-versus-delay curves are in `results/experiments/E1-operating-curves/curves.csv` and in "
                       "the terminal's Experiments tab."))
    parts.append("\n### E3/E4 - heavy tails, outliers, autocorrelation, volatility clustering\n")
    parts.append("ARL0 (mean observations to the first false alarm; nominal 500) when the noise departs from the i.i.d. Gaussian "
                 "assumption under which every threshold was calibrated:\n")
    parts.append(T.md(T.robustness_table(), {c: "{:.0f}" for c in ["gaussian", "t5", "t3", "outliers_1pct", "ar_0.3", "ar_0.6", "garch"]}))
    parts.append("\nMean delay for a one-standard-deviation shift under the same noise:\n")
    parts.append(T.md(T.robustness_delay_table(), {c: "{:.1f}" for c in ["gaussian", "t3", "outliers_1pct", "ar_0.6"]}))
    parts.append("\n![E3/E4](figures/report_e34_arl.png)\n")
    parts.append(n("e34"))
    pm = T.tab("E3-E4-robustness", "prior_sensitivity")
    if not pm.empty:
        parts.append("\nBOCPD prior sensitivity (threshold fixed at the calibrated setting, expected regime length 250):\n")
        parts.append(T.md(pm[["setting", "arl0_mean", "sadd_mean_delta1", "detected_delta1"]],
                          {"arl0_mean": "{:.0f}", "sadd_mean_delta1": "{:.1f}", "detected_delta1": "{:.0%}"}))
    parts.append("\n### E5 - multiple change points: precision and recall\n")
    parts.append("F1 by noise type (online: an alarm within 60 points of a change counts; offline: within 5 points), 200 series "
                 "of 1,000 points with regimes of mean length 120:\n")
    parts.append(T.md(T.e5_table()))
    parts.append(n("e5"))
    parts.append("\n### E6 - volatility changes\n")
    parts.append("Mean delay (share detected) by variance ratio:\n")
    parts.append(T.md(T.pair_table("E6-volatility")))
    g = T.tab("E6-volatility", "garch_null")
    if not g.empty:
        parts.append("\nFalse alarms when volatility clusters (GARCH(1,1), no regime change), ARL0:\n")
        g = g.assign(detector=g["detector"].map(lambda m: T.DET_LABEL.get(m, m)))
        parts.append(T.md(g[["detector", "arl0_mean", "arl0_median"]].rename(columns={"detector": "Detector"}),
                          {"arl0_mean": "{:.0f}", "arl0_median": "{:.0f}"}))
    parts.append(n("e6"))
    parts.append("\n### E7 - correlation and relationship breaks\n")
    parts.append(T.md(T.pair_table("E7-correlation-beta")))
    parts.append(n("e7"))
    parts.append("\n### E8 - hidden semi-Markov versus hidden Markov\n")
    e8 = T.tab("E8-hsmm-vs-hmm", "pairs")
    if not e8.empty:
        s = pd.DataFrame([{"Model": "HSMM (nonparametric durations)", "test log-lik / obs": e8.ll_hsmm.mean(),
                           "boundary F1": e8.f1_hsmm.mean(), "state accuracy": e8.acc_hsmm.mean(),
                           "mean duration (true 60)": e8.hsmm_mean_duration.mean()},
                          {"Model": "HMM (geometric durations)", "test log-lik / obs": e8.ll_hmm.mean(),
                           "boundary F1": e8.f1_hmm.mean(), "state accuracy": e8.acc_hmm.mean(),
                           "mean duration (true 60)": e8.hmm_mean_duration.mean()}])
        parts.append(T.md(s, {"test log-lik / obs": "{:.4f}", "boundary F1": "{:.3f}", "state accuracy": "{:.3f}",
                              "mean duration (true 60)": "{:.1f}"}))
    parts.append(n("e8"))
    parts.append("\n## 4. Real data\n")
    parts.append(f"### Company monitors\n\n{idx['n_series']} series were replayed at their publication dates: eight SEC "
                 "fundamentals per company where tagged, customer concentration (AAOI, LITE), Census and BLS industry series, "
                 "weekly volatility, volume, correlation and beta for every stock, credit spreads and the stock-bond correlation. "
                 "Alerts by family and label:\n")
    parts.append(T.md(by_fam))
    parts.append(n("monitor"))
    for fig, cap in (("report_case_nvda_revenue.png", "NVIDIA revenue growth"), ("report_case_intc_gm.png", "Intel gross margin"),
                     ("report_case_nvda_gm.png", "NVIDIA gross margin (masking)"), ("report_case_celh_revenue.png", "Celsius revenue growth"),
                     ("report_case_aaoi_customers.png", "AAOI customer concentration"), ("report_case_gz.png", "Credit spreads"),
                     ("report_case_spy_vol.png", "S&P 500 volatility regimes")):
        parts.append(f"\n![{cap}](figures/{fig})\n")
        parts.append(n("case_" + fig.split(".")[0], ""))
    if not recent.empty:
        parts.append("\nEconomically meaningful alerts on fundamentals, orders and customer concentration raised since "
                     "January 2025 (dates are when the alarm and the classification became possible):\n")
        parts.append(T.md(recent.head(25)))
    parts.append("\n### R1 - do economically meaningful alerts persist?\n")
    if r1:
        rates = r1["metrics"]["confirmation_rate"]
        a = T.tab("R1-fundamental-alerts", "alerts")
        ev = a[a.n_future == 4]
        rows = []
        for lab in ("economically_meaningful", "statistical_anomaly"):
            gg = ev[ev.label == lab]
            k, nn = int(gg.confirmed.sum()), len(gg)
            lo, hi = wilson_ci(k, nn)
            rows.append({"Alert label": lab, "evaluable": nn, "confirmed": k, "rate": k / nn if nn else np.nan,
                         "95% interval": f"{lo:.2f}-{hi:.2f}"})
        parts.append(T.md(pd.DataFrame(rows), {"rate": "{:.2f}"}))
        parts.append(f"\nUnconditional rate of material moves (two-sided, all company-quarters): {rates['base_rate_two_sided']:.2f}.\n")
        parts.append("\n![R1](figures/report_r1_confirmation.png)\n")
        bm = T.tab("R1-fundamental-alerts", "by_metric")
        if not bm.empty:
            parts.append("\nBy metric:\n")
            parts.append(T.md(bm, {"confirmed": "{:.2f}"}))
        ds = T.tab("R1-fundamental-alerts", "delay_summary")
        if not ds.empty:
            parts.append("\nOnline detection against the hindsight segmentation (Fearnhead MAP with all data):\n")
            parts.append(T.md(ds, {"detected_share": "{:.2f}", "median_delay": "{:.1f}", "mean_delay": "{:.1f}"}))
    parts.append(n("r1"))
    x1 = T.tab("X1-naive-rule-baseline", "summary")
    if not x1.empty:
        parts.append("\n" + n("x1") + "\n")
        parts.append(T.md(x1, {"rate": "{:.3f}", "ci_lo": "{:.3f}", "ci_hi": "{:.3f}"}))
        parts.append("\n" + n("x1_after"))
    parts.append("\n### R2 - volatility regimes in a systematic setting (SPY, backtest)\n")
    fl = T.tab("R2-spy-volatility", "forecast_losses")
    if not fl.empty:
        parts.append("One-day-ahead variance forecasts, mean QLIKE loss (lower is better):\n")
        q = fl.pivot(index="forecaster", columns="period", values="qlike").reset_index()
        q = q[["forecaster"] + [c for c in ("train", "validation", "test") if c in q.columns]]
        parts.append(T.md(q, {c: "{:.4f}" for c in ("train", "validation", "test")}))
        parts.append("\nDiebold-Mariano tests on the test period (negative mean difference = BOCPD better):\n")
        parts.append(T.md(T.tab("R2-spy-volatility", "dm_tests")[["comparison", "mean_diff", "t", "p_less", "n"]],
                          {"mean_diff": "{:.5f}", "t": "{:.2f}", "p_less": "{:.3f}"}))
        vt = T.tab("R2-spy-volatility", "vol_targeting")
        parts.append("\nVolatility targeting (weekly rebalancing, weight = min(12% / forecast, 1), 2 bp per unit of turnover, "
                     "cash earns nothing):\n")
        parts.append(T.md(vt, {"ann_return": "{:.2%}", "ann_vol": "{:.2%}", "sharpe": "{:.3f}", "max_drawdown": "{:.1%}",
                               "avg_weight": "{:.2f}", "turnover_per_year": "{:.1f}"}))
    parts.append(n("r2"))
    parts.append("\n### R3 - stock-bond correlation regimes\n")
    ls = T.tab("R3-stock-bond-correlation", "log_scores")
    if not ls.empty:
        parts.append(T.md(ls, {"mean_log_score": "{:.4f}"}))
        parts.append("\n![Stock-bond correlation](figures/report_stock_bond_corr.png)\n")
    parts.append(n("r3"))
    x2 = T.tab("X2-tails-vs-regimes", "log_scores")
    if not x2.empty:
        parts.append("\nX2 (post hoc), test-period mean log scores:\n")
        parts.append(T.md(x2, {"mean_log_score_test": "{:.4f}"}))
    parts.append("\n## 5. Failed experiments, negative results and surprises\n")
    parts.append(n("failures"))
    parts.append("\n## 6. Limitations\n")
    parts.append(n("limitations", STATIC_LIMITS))
    parts.append("\n## 7. Reproduce\n")
    parts.append(STATIC_REPRO)
    text = "\n\n".join(p.strip("\n") for p in parts if p and p.strip())
    (ROOT / "docs" / "REPORT.md").write_text(text + "\n", encoding="utf-8")
    print("wrote docs/REPORT.md")


STATIC_BUILT = """* **Detectors, from scratch** (`src/ftm/detectors/`): CUSUM in log-likelihood-ratio, tabular and self-starting form with
  exact average run lengths (Brook-Evans), Siegmund's approximation and simulation; Page-Hinkley; Wald's SPRT with exact
  operating characteristics; Shiryaev-Roberts and Shiryaev's Bayesian procedure; likelihood-ratio tests (GLR profiles,
  CUSUM-KS, Chow, sup-F with simulated Andrews critical values, OLS-CUSUM, window-limited GLR); Bayesian online change-point
  detection with six conjugate models; optimal partitioning, PELT, binary segmentation and segment neighbourhood; Fearnhead's
  exact Bayesian segmentation; a Gaussian hidden semi-Markov model with censored forward-backward, EM and Viterbi.
* **Checks**: BOCPD and Fearnhead equal brute-force enumeration; PELT and friends equal ruptures; Page-Hinkley equals river;
  the HSMM with geometric durations equals hmmlearn's HMM; OLS-CUSUM equals statsmodels; CUSUM ARLs match published values;
  the browser engine matches Python on 34 golden checks.
* **Data, point in time**: SEC XBRL company facts with filing dates, derived quarters and tag splicing checks; dimensional XBRL
  for customer concentration; Census M3 and BLS producer prices; the Federal Reserve's credit spread; Treasury yields; market
  prices used only for derived statistics.
* **Company monitor**: process estimates, online detection replayed at filing dates, hindsight segmentation, alerts with
  magnitudes, intervals, before/after tests and evidence, and a classification into economically meaningful changes and
  statistical anomalies; a time-machine replay of what the hindsight view looked like at any past date.
* **Interface**: a static research terminal (monitor with time-machine slider, detector lab with CSV upload, streaming demo,
  experiments, interactive mathematics), a REST API and a command line."""

STATIC_LIMITS = """* **Small samples.** Quarterly fundamentals give 10 to 75 observations per series; every interval is wide and R1 pools
  across companies and metrics to have any power at all.
* **Persistence.** Year-over-year growth rates overlap and margins are persistent, so the i.i.d. mean-shift model cuts
  slow drifts into regimes; the materiality, persistence and robustness checks are what keep that from becoming a flood of
  meaningful alerts, and E4 shows how badly i.i.d.-calibrated thresholds behave under autocorrelation.
* **Outliers and masking.** One-off charges look like level shifts for two quarters, and a regime that absorbed them hides
  the next change (NVIDIA's gross margin in 2023).
* **Revisions.** FRED series are latest vintages; only their publication lag is modelled.
* **Coverage.** Standard us-gaap tags only; some lines stop being tagged (Coherent's operating income after 2024) or are
  defined differently (FTAI's cost of sales, Caterpillar's Financial Products revenue).
* **Third-party prices.** Market statistics come from a third-party source and are published only as derived statistics,
  so the market charts cannot be reproduced from this repository without re-downloading the data.
* **No live use.** Thresholds were calibrated to synthetic false-alarm rates; nothing has been tested prospectively."""

STATIC_REPRO = """```bash
pip install -e ".[dev]"
export FTM_GENERIC_UA=1                      # or SEC_USER_AGENT="Name email" as SEC asks
python scripts/fetch_data.py                 # data/ (git-ignored), provenance.jsonl
python scripts/calibrate_monitor.py          # results/calibration/monitor_thresholds.json
python scripts/run_monitors.py               # results/monitor/
FTM_WORKERS=6 python scripts/run_experiments.py --exp all
python scripts/make_figures.py && python scripts/make_report_figures.py
python scripts/write_report.py && python scripts/export_integrations.py && python scripts/export_web.py
```

Synthetic experiments are deterministic given their seeds; real-data results depend on the download date (SEC facts and FRED
series are revised and extended)."""


if __name__ == "__main__":
    main()
