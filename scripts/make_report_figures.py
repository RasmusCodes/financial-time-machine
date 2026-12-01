"""Figures for docs/REPORT.md from results/ (real-data case studies and experiment summaries).

    python scripts/make_report_figures.py

Real-data figures use only public-domain values or derived statistics (no prices).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MON = ROOT / "results" / "monitor" / "series"
EXP = ROOT / "results" / "experiments"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.titlesize": 10, "text.parse_math": False})
C = {"data": "#2f2e2a", "a": "#14594b", "b": "#b45a14", "c": "#2b5c9e", "grey": "#9a978e", "red": "#b42318",
     "meaningful": "#b42318", "anomaly": "#b45a14", "pending": "#9a978e"}
LAB = {"economically_meaningful": "meaningful", "statistical_anomaly": "anomaly", "pending": "pending"}


def load(name):
    return json.loads((MON / f"{name}.json").read_text(encoding="utf-8"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def case(name, title, fname, ylab, values_key="observations"):
    r = load(name)
    d = pd.to_datetime(r["dates"])
    if values_key == "observations":
        v = np.array([o["value"] for o in r["observations"]], dtype=float)
    else:
        v = np.array(r["derived_values"], dtype=float)
    fig, ax = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot(d, v, ".-", ms=3, lw=0.6, color=C["data"], label="as first reported" if values_key == "observations" else "derived value")
    for s in r["hindsight"]["segments"]:
        ax[0].hlines(s["mean"], pd.Timestamp(s["start"]), pd.Timestamp(s["end"]), color=C["c"], lw=2, alpha=0.6)
    ax[0].plot([], [], color=C["c"], lw=2, alpha=0.6, label="hindsight regimes (all data)")
    for a in r["alerts"]:
        lab = LAB[a["classification"]["label"]]
        ax[0].axvline(pd.Timestamp(a["change_date"]), color=C[lab], ls="--", lw=1)
    for lab in ("meaningful", "anomaly"):
        ax[0].plot([], [], color=C[lab], ls="--", lw=1, label=f"alert: {lab} (decided point in time)")
    ax[0].set_ylabel(ylab)
    ax[0].set_title(title)
    ax[0].legend(frameon=False, fontsize=7, loc="best")
    rp = np.array([np.nan if x is None else x for x in r["online"]["recent_prob"]], dtype=float)
    ax[1].plot(d, rp, color=C["a"], lw=1, label=f"P(change in last {r['online']['window']} obs | data so far)")
    ax[1].axhline(r["online"]["threshold"], color=C["red"], lw=0.8, label="calibrated threshold")
    ax[1].set_ylim(0, 1.02)
    ax[1].legend(frameon=False, fontsize=7, loc="upper left")
    save(fig, fname)


def corr_case():
    r = load("MARKET__stock_bond_corr")
    d = pd.to_datetime(r["dates"])
    rc = np.array([np.nan if x is None else x for x in r["derived"]["rolling_26w_corr"]], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(d, rc, color=C["grey"], lw=0.8, label="26-week rolling correlation")
    p = EXP / "R3-stock-bond-correlation" / "posterior_corr_weekly.csv"
    if p.exists():
        t = pd.read_csv(p)
        ax.plot(pd.to_datetime(t["week"]), t["bocpd_corr"], color=C["a"], lw=1.2, label="BOCPD posterior correlation (online)")
    for a in r["alerts"]:
        if a["classification"]["label"] == "economically_meaningful":
            ax.axvline(pd.Timestamp(a["change_date"]), color=C["b"], ls=":", lw=0.8)
    ax.axhline(0, color=C["data"], lw=0.5)
    ax.set_title("S&P 500 ETF weekly returns vs weekly change in the 10-year Treasury yield (derived statistics)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "report_stock_bond_corr.png")


def e2_chart():
    p = EXP / "E2-matched-arl" / "delays.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for name, g in t.groupby("detector"):
        g = g.sort_values("delta")
        style = "--" if name in ("cusum_oracle", "shiryaev_roberts") else "-"
        ax.plot(g["delta"], g["sadd_mean"], style, marker="o", ms=3, lw=1.2, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("shift size (standard deviations)")
    ax.set_ylabel("mean detection delay (observations)")
    ax.set_title("E2: delay at a matched false-alarm rate (ARL0 = 500); dashed = oracle procedures")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, "report_e2_delays.png")


def e34_chart():
    p = EXP / "E3-E4-robustness" / "robustness.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    piv = t.pivot(index="detector", columns="noise", values="arl0_ratio")
    cols = [c for c in ["gaussian", "t5", "t3", "outliers_1pct", "ar_0.3", "ar_0.6", "garch"] if c in piv.columns]
    piv = piv[cols]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    x = np.arange(len(cols))
    w = 0.8 / len(piv.index)
    for i, (det, row) in enumerate(piv.iterrows()):
        ax.bar(x + i * w - 0.4 + w / 2, row.values, width=w, label=det)
    ax.set_xticks(x, cols)
    ax.set_yscale("log")
    ax.axhline(1, color=C["data"], lw=0.8)
    ax.axhline(0.5, color=C["red"], lw=0.8, ls="--")
    ax.set_ylabel("ARL0 / nominal 500")
    ax.set_title("E3/E4: false-alarm rate when the noise is not i.i.d. Gaussian (thresholds calibrated on Gaussian noise)")
    ax.legend(frameon=False, fontsize=6.5, ncol=3)
    save(fig, "report_e34_arl.png")


def r1_chart():
    p = EXP / "R1-fundamental-alerts" / "result.json"
    if not p.exists():
        return
    r = json.loads(p.read_text())
    t = pd.read_csv(EXP / "R1-fundamental-alerts" / "alerts.csv")
    ev = t[t["n_future"] == 4]
    rates = []
    for lab in ("economically_meaningful", "statistical_anomaly"):
        g = ev[ev.label == lab]
        k, n = int(g.confirmed.sum()), len(g)
        from ftm.evaluation import wilson_ci
        lo, hi = wilson_ci(k, n)
        rates.append((LAB[lab], k / n if n else np.nan, lo, hi, n))
    base = r["metrics"]["confirmation_rate"]["base_rate_two_sided"]
    fig, ax = plt.subplots(figsize=(5.5, 3))
    for i, (lab, p_, lo, hi, n) in enumerate(rates):
        ax.bar(i, p_, color=C[lab], alpha=0.8)
        ax.errorbar(i, p_, yerr=[[p_ - lo], [hi - p_]], color=C["data"], capsize=4)
        ax.text(i, hi + 0.02, f"n = {n}", ha="center", fontsize=8)
    ax.axhline(base, color=C["grey"], ls="--", label=f"base rate of material moves {base:.2f}")
    ax.set_xticks(range(len(rates)), [r_[0] for r_ in rates])
    ax.set_ylabel("confirmed over the next 4 quarters")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("R1: do alerts on fundamentals persist? (95% Wilson intervals)")
    save(fig, "report_r1_confirmation.png")


def cover():
    """Project-page cover: NVIDIA revenue growth as filed, over the run-length posterior (public SEC data)."""
    r = load("NVDA__revenue_yoy")
    d = pd.to_datetime(r["dates"])
    v = np.array([o["value"] for o in r["observations"]], dtype=float)
    R = np.array(r["online"]["run_length_posterior"], dtype=float)
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})
    ax[0].plot(d, v, "-", lw=1.3, color=C["data"])
    ax[0].plot(d, v, "o", ms=2.5, color=C["data"])
    for a in r["alerts"]:
        if a["classification"]["label"] == "economically_meaningful":
            ax[0].axvline(pd.Timestamp(a["change_date"]), color=C["a"], ls="--", lw=0.9)
    ax[0].set_ylabel("revenue growth, % y/y")
    ax[0].set_title("NVIDIA revenue growth as filed with the SEC, and the detector's belief about regime age")
    t = np.arange(len(d))
    ax[1].imshow(np.log10(np.maximum(R.T[:40], 1e-5)), aspect="auto", origin="lower", cmap="Greens", vmin=-5, vmax=0,
                 extent=[matplotlib.dates.date2num(d[0]), matplotlib.dates.date2num(d[-1]), 0, 40])
    ax[1].plot(d, r["online"]["map_run_length"], color=C["red"], lw=0.8)
    ax[1].set_ylabel("quarters in regime")
    ax[1].xaxis_date()
    save(fig, "cover.png")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    cover()
    case("NVDA__revenue_yoy", "NVIDIA revenue growth (SEC filings, as first reported)", "report_case_nvda_revenue.png",
         "% year over year")
    case("INTC__gross_margin", "Intel gross margin (SEC filings, as first reported)", "report_case_intc_gm.png", "%")
    case("NVDA__gross_margin", "NVIDIA gross margin: after an outlier quarter, the 2023 rise is flagged three quarters late",
         "report_case_nvda_gm.png", "%")
    case("CELH__revenue_yoy", "Celsius revenue growth (SEC filings)", "report_case_celh_revenue.png", "% year over year")
    case("MARKET__credit_spread_gz", "Gilchrist-Zakrajsek corporate credit spread (Federal Reserve)", "report_case_gz.png", "pp")
    case("SPY__realized_vol", "S&P 500 ETF weekly realised volatility (log variance, derived)", "report_case_spy_vol.png",
         "log weekly variance")
    case("AAOI__customer_top1_share_annual", "Applied Optoelectronics: largest customer, share of revenue (10-K)",
         "report_case_aaoi_customers.png", "% of revenue")
    corr_case()
    e2_chart()
    e34_chart()
    r1_chart()
