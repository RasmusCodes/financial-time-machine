"""Table builders for docs/REPORT.md: every number is read from results/ (imported by write_report.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results" / "experiments"
MON = ROOT / "results" / "monitor"


def res(eid):
    p = EXP / eid / "result.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def tab(eid, name):
    p = EXP / eid / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def md(df: pd.DataFrame, floatfmt: dict | None = None, index=False) -> str:
    if df.empty:
        return "_(not available)_"
    df = df.copy()
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    cells.append("-")
                else:
                    cells.append(floatfmt.get(c, "{:.3g}").format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def scorecard() -> pd.DataFrame:
    rows = []
    for rj in sorted(EXP.glob("*/result.json")):
        r = json.loads(rj.read_text(encoding="utf-8"))
        for v in r.get("verdicts", []):
            rows.append({"Hypothesis": v["id"], "Experiment": r["experiment_id"], "Data": r["data_class"],
                         "Statement": v["statement"], "Result": v["result"], "Evidence": v["evidence"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    key = df["Hypothesis"].str.extract(r"H(\d+)")[0].astype(float)
    df = df.assign(_k=key, _p=df["Hypothesis"].str.contains("post-hoc")).sort_values(["_k", "_p"]).drop(columns=["_k", "_p"])
    return df


DET_LABEL = {"bocpd": "BOCPD (w = 10, registered)", "bocpd_w50": "BOCPD (w = 50, post hoc)",
             "cusum_oracle": "CUSUM, oracle", "shiryaev_roberts": "Shiryaev-Roberts, oracle",
             "cusum_selfstart": "CUSUM, self-starting", "glr_selfstart": "GLR, self-starting",
             "page_hinkley": "Page-Hinkley", "rolling_z": "Rolling z-score", "two_window_mean": "Two-window t-test",
             "bocpd_huber": "BOCPD + Huber clip", "cusum_selfstart_huber": "CUSUM self-start + Huber",
             "bocpd_prewhiten": "BOCPD + prewhitening", "cusum_selfstart_prewhiten": "CUSUM self-start + prewhitening",
             "bocpd_var": "BOCPD variance (w = 10)", "bocpd_var_w50": "BOCPD variance (w = 50, post hoc)",
             "cusum_logsq": "CUSUM on log squares", "two_window_var": "Two-window variance ratio",
             "bocpd_corr": "BOCPD Inverse-Wishart (w = 20)", "bocpd_corr_w50": "BOCPD Inverse-Wishart (w = 50, post hoc)",
             "two_window_corr": "Two-window correlation", "bocpd_beta": "BOCPD regression (w = 20)",
             "bocpd_beta_w50": "BOCPD regression (w = 50, post hoc)", "two_window_beta": "Two-window beta",
             "pelt_bic": "PELT (BIC penalty)", "binseg_bic": "Binary segmentation (BIC)", "fearnhead_map": "Fearnhead MAP",
             "fearnhead_p50": "Fearnhead, P(change) > 0.5"}


def setting_label(s: str) -> str:
    try:
        d = ast.literal_eval(s)                     # settings are written as Python dict literals by the experiments
    except (ValueError, SyntaxError):
        return s
    if "ratio" in d:
        return f"variance x{d['ratio']:g}"
    if "rho0" in d:
        return f"correlation {d['rho0']:g} -> {d['rho1']:g}"
    if "b0" in d:
        return f"beta {d['b0']:g} -> {d['b1']:g}"
    return s


def e2_table() -> pd.DataFrame:
    t = tab("E2-matched-arl", "delays")
    if t.empty:
        return t
    sadd = t.pivot(index="detector", columns="delta", values="sadd_mean")
    det = t.pivot(index="detector", columns="delta", values="detected")
    out = pd.DataFrame(index=sadd.index)
    for d in sadd.columns:
        out[f"delta {d:g}"] = [f"{s:.1f} ({p:.0%})" if np.isfinite(s) else f"- ({p:.0%})" for s, p in zip(sadd[d], det[d])]
    cal = tab("E2-matched-arl", "calibration").set_index("detector")
    out["ARL0 on fresh paths"] = cal["arl0_test_mean"].reindex(out.index).map(lambda v: f"{v:.0f}")
    order = ["cusum_oracle", "shiryaev_roberts", "glr_selfstart", "cusum_selfstart", "page_hinkley", "bocpd", "bocpd_w50",
             "two_window_mean", "rolling_z"]
    out = out.reindex([o for o in order if o in out.index])
    out.index = [DET_LABEL.get(i, i) for i in out.index]
    return out.reset_index().rename(columns={"index": "Detector"})


def robustness_table() -> pd.DataFrame:
    t = tab("E3-E4-robustness", "robustness")
    if t.empty:
        return t
    piv = t.pivot(index="detector", columns="noise", values="arl0_mean")
    cols = [c for c in ["gaussian", "t5", "t3", "outliers_1pct", "ar_0.3", "ar_0.6", "garch"] if c in piv.columns]
    piv = piv[cols].round(0)
    order = ["bocpd", "bocpd_w50", "cusum_selfstart", "glr_selfstart", "page_hinkley", "two_window_mean", "bocpd_huber",
             "cusum_selfstart_huber", "bocpd_prewhiten", "cusum_selfstart_prewhiten"]
    piv = piv.reindex([o for o in order if o in piv.index])
    piv.index = [DET_LABEL.get(i, i) for i in piv.index]
    return piv.reset_index().rename(columns={"index": "Detector (ARL0, nominal 500)"})


def robustness_delay_table() -> pd.DataFrame:
    t = tab("E3-E4-robustness", "robustness")
    if t.empty:
        return t
    piv = t.pivot(index="detector", columns="noise", values="sadd_mean_delta1")
    cols = [c for c in ["gaussian", "t3", "outliers_1pct", "ar_0.6"] if c in piv.columns]
    piv = piv[cols].round(1)
    piv.index = [DET_LABEL.get(i, i) for i in piv.index]
    return piv.reset_index().rename(columns={"index": "Detector (mean delay, 1-sd shift)"})


def e5_table() -> pd.DataFrame:
    t = tab("E5-multiple-changes", "precision_recall")
    if t.empty:
        return t
    t = t.copy()
    t["method"] = t["method"].map(lambda m: DET_LABEL.get(m, m))
    piv = t.pivot_table(index=["mode", "method"], columns="noise", values="f1")
    cols = [c for c in ["gaussian", "t3", "ar_0.5"] if c in piv.columns]
    piv = piv[cols].round(3)
    pr = t[t.noise == "gaussian"].set_index(["mode", "method"])[["precision", "recall"]].round(3)
    piv = piv.join(pr.rename(columns={"precision": "precision (Gaussian)", "recall": "recall (Gaussian)"}))
    return piv.reset_index()


def pair_table(eid) -> pd.DataFrame:
    t = tab(eid, "delays")
    if t.empty:
        return t
    t = t.copy()
    t["detector"] = t["detector"].map(lambda m: DET_LABEL.get(m, m))
    t["cell"] = [f"{s:.1f} ({d:.0%})" if np.isfinite(s) else f"- ({d:.0%})" for s, d in zip(t["sadd_mean"], t["detected"])]
    t["setting"] = t["setting"].map(setting_label)
    piv = t.pivot(index="detector", columns="setting", values="cell").fillna("")
    return piv.reset_index().rename(columns={"detector": "Detector"})


def monitor_summary() -> tuple[pd.DataFrame, pd.DataFrame]:
    a = pd.read_csv(MON / "alerts.csv")
    idx = json.loads((MON / "index.json").read_text(encoding="utf-8"))
    fam = {s["metric"]: s.get("family") for s in idx["series"]}
    a["family"] = a["metric"].map(fam)
    by = a.groupby(["family", "label"]).size().unstack(fill_value=0)
    by = by.reindex(columns=[c for c in ["economically_meaningful", "statistical_anomaly", "pending"] if c in by.columns])
    recent = a[(a.label == "economically_meaningful") & (pd.to_datetime(a.alarm_known_at) >= pd.Timestamp("2025-01-01"))]
    recent = recent[recent.family.isin(["fundamentals", "orders", "customers"])]
    recent = recent.sort_values("alarm_known_at", ascending=False)[["entity", "metric", "change_date", "alarm_known_at",
                                                                     "decision_known_at", "title"]]
    return by.reset_index(), recent
