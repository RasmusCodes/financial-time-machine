"""Export everything the web terminal needs into web/data/ (and golden values for the JS parity tests).

    python scripts/export_web.py

Policy checks (fail closed): series built on third-party prices never export prices or returns; Moody's-based
series export detector outputs only; every exported file is scanned for local paths and e-mail addresses.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ftm import MODEL_VERSION  # noqa: E402
from ftm.data.provenance import ProvenanceLog, utc_now  # noqa: E402
from ftm.data.universe import load_universe  # noqa: E402
from ftm.detectors import (NormalInverseGamma, ZeroMeanNormalIG, arl_brook_evans, bocpd, ConstantHazard, cusum,  # noqa: E402
                           glr_mean_online, NormalMeanCost, NormalMeanVarCost, page_hinkley, pelt, penalty,
                           self_starting_cusum, self_starting_transform, two_window_mean, wald_oc_asn_gaussian)
from ftm.monitor import load_metric_config  # noqa: E402

WEB = ROOT / "web"
OUT = WEB / "data"
MON = ROOT / "results" / "monitor"
EXP = ROOT / "results" / "experiments"
STRIP_VALUES = {"credit_spread_baa"}          # Moody's: detector outputs only
BAD = [re.compile(p) for p in (r"C:\\\\Users", r"C:/Users", r"\\Users\\", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}")]


def rnd(v, nd=5):
    if isinstance(v, float):
        return None if not np.isfinite(v) else float(f"{v:.{nd}g}")
    if isinstance(v, list):
        return [rnd(x, nd) for x in v]
    if isinstance(v, dict):
        return {k: rnd(x, nd) for k, x in v.items()}
    return v


def slim_series(r: dict) -> dict:
    r = dict(r)
    if r.get("metric") in STRIP_VALUES:
        r.pop("derived_values", None)
        r["observations"] = [{k: o[k] for k in ("date", "known_at") if k in o} for o in r.get("observations", [])]
        for a in r.get("alerts", []):
            a.get("evidence", {}).pop("observations", None)
        r["values_withheld"] = "third-party series (Moody's via FRED): only detector outputs are published"
    if r.get("licence") == "vendor-derived-only":
        assert all("value" not in o for o in r.get("observations", [])) or r["metric"] in ("realized_vol", "abnormal_volume"), r["metric"]
    hz = r.get("hindsight") or {}
    if hz and r.get("n", 0) > 400:
        # long weekly series: keep the posterior change probabilities only where they matter
        p = hz.get("fearnhead_cp_prob")
        if p is not None:
            hz["fearnhead_cp_prob"] = [x if (x or 0) >= 0.01 else 0 for x in p]
    return rnd(r)


def export_monitor(prov):
    dst = OUT / "monitor" / "series"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    idx = json.loads((MON / "index.json").read_text(encoding="utf-8"))
    for s in idx["series"]:
        r = json.loads((MON / s["file"]).read_text(encoding="utf-8"))
        (dst / Path(s["file"]).name).write_text(json.dumps(slim_series(r), separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (OUT / "monitor" / "index.json").write_text(json.dumps(rnd(idx), indent=0, allow_nan=False), encoding="utf-8")
    alerts = pd.read_csv(MON / "alerts.csv")
    alerts.to_csv(OUT / "monitor" / "alerts.csv", index=False, lineterminator="\n")


def export_experiments():
    out = []
    dl = OUT / "downloads"
    if dl.exists():
        shutil.rmtree(dl)
    dl.mkdir(parents=True)
    for d in sorted(p for p in EXP.iterdir() if p.is_dir()):
        rj = d / "result.json"
        if not rj.exists():
            continue
        r = json.loads(rj.read_text(encoding="utf-8"))
        tables = {}
        for name, meta in r.get("tables", {}).items():
            df = pd.read_csv(d / meta["path"])
            tables[name] = json.loads(df.to_json(orient="split", index=False))
            shutil.copy(d / meta["path"], dl / f"{r['experiment_id']}__{meta['path']}")
        shutil.copy(rj, dl / f"{r['experiment_id']}__result.json")
        out.append({k: r[k] for k in ("experiment_id", "title", "data_class", "started_at", "finished_at", "settings",
                                      "verdicts", "metrics", "notes", "model_version", "code")} | {"tables": tables})
    (OUT / "experiments.json").write_text(json.dumps(rnd(out), separators=(",", ":"), allow_nan=False), encoding="utf-8")


def golden():
    rng = np.random.default_rng(20261129)
    x1 = np.r_[rng.normal(0, 1, 120), rng.normal(1.5, 1, 80), rng.normal(-0.5, 2, 100)]
    x2 = np.r_[rng.normal(0, 1, 150), rng.normal(0, 2.5, 150)]
    m1 = NormalInverseGamma(mu0=float(np.mean(x1[:30])), kappa0=0.05, alpha0=2.0, beta0=float(np.std(x1[:30], ddof=1)) ** 2)
    b1 = bocpd(x1, m1, ConstantHazard(100), window=5, threshold=0.5, store_max=40)
    m2 = ZeroMeanNormalIG.from_data(x2[:30], alpha0=2.0)
    b2 = bocpd(x2, m2, ConstantHazard(150), window=8, threshold=0.6, store_max=40)
    z = (x1 - x1[:50].mean()) / x1[:50].std()
    cu = cusum(z, k=0.5, h=4.0)
    sst = self_starting_transform(x1, min_obs=4)
    ssc = self_starting_cusum(x1, k=0.5, h=4.0, min_obs=6)
    ph = page_hinkley(x1, delta=0.1, threshold=8.0, alpha=1.0, min_instances=20)
    gl = glr_mean_online(z, window=80, threshold=9.0)
    tw = two_window_mean(x1, w=10, W=40, threshold=4.0)
    p1 = pelt(NormalMeanVarCost(add=1e-6).fit(x1), x1.size, penalty("bic", x1.size, 2), min_size=2)
    p2 = pelt(NormalMeanCost(1.0).fit(x1), x1.size, 10.0)
    oc = wald_oc_asn_gaussian([0.0, 0.25, 0.5], 0.0, 0.5, 1.0, 0.05, 0.05)
    g = {"x1": x1.tolist(), "x2": x2.tolist(),
         "bocpd_nig": {"prior": [m1.mu0, m1.kappa0, m1.alpha0, m1.beta0], "lam": 100, "window": 5, "threshold": 0.5,
                       "recent": b1.recent_prob.tolist(), "cp": b1.cp_prob.tolist(), "map_rl": b1.map_rl.tolist(),
                       "log_pred": b1.log_pred.tolist(), "pred_var": b1.pred_var.tolist(), "alarms": b1.alarms.tolist(),
                       "locations": b1.locations.tolist(), "regime_mean": b1.params["mean"].tolist(),
                       "rl_row_150": b1.rl_posterior[150].astype(float).tolist()},
         "bocpd_var": {"prior": [m2.alpha0, m2.beta0], "lam": 150, "window": 8, "threshold": 0.6,
                       "recent": b2.recent_prob.tolist(), "log_pred": b2.log_pred.tolist(), "alarms": b2.alarms.tolist()},
         "cusum": {"z": z.tolist(), "k": 0.5, "h": 4.0, "stat": cu.statistic.tolist(), "alarms": cu.alarms.tolist(),
                   "locations": cu.locations.tolist()},
         "self_starting": {"u": [None if not np.isfinite(v) else v for v in sst], "cusum_alarms": ssc.alarms.tolist(),
                           "cusum_locations": ssc.locations.tolist()},
         "page_hinkley": {"alarms": ph.alarms.tolist(), "stat": ph.statistic.tolist()},
         "glr": {"alarms": gl.alarms.tolist(), "stat": [None if not np.isfinite(v) else v for v in gl.statistic]},
         "two_window": {"alarms": tw.alarms.tolist(), "stat": [None if not np.isfinite(v) else v for v in tw.statistic]},
         "pelt": {"meanvar": p1.changepoints.tolist(), "mean_beta10": p2.changepoints.tolist(),
                  "beta_bic": penalty("bic", x1.size, 2)},
         "arl": [{"k": 0.5, "h": h, "mu": mu, "arl": arl_brook_evans(0.5, h, mu, m=150)} for h in (3.0, 4.0, 5.0) for mu in (0.0, 1.0)],
         "wald": {"theta": [0.0, 0.25, 0.5], "oc": oc[0].tolist(), "asn": oc[1].tolist()}}
    (OUT / "golden.json").write_text(json.dumps(g, allow_nan=False), encoding="utf-8")


def meta(prov):
    uni = load_universe()
    cfg = load_metric_config()
    thr = json.loads((ROOT / "results" / "calibration" / "monitor_thresholds.json").read_text(encoding="utf-8"))
    recs = []
    for k, v in sorted(prov.items()):
        if k.startswith("treasury.par_curve.") and not k.endswith(("1990", str(pd.Timestamp.today().year))):
            continue
        recs.append({f: v.get(f) for f in ("dataset", "source", "url", "licence", "licence_meaning", "retrieved_at", "sha256",
                                           "time_semantics", "notes")})
    m = {"schema": "ftm.web-meta/1", "generated_at": utc_now(), "model_version": MODEL_VERSION,
         "companies": uni["companies"], "metrics": cfg["metrics"], "frequencies": cfg["frequencies"],
         "thresholds": thr["thresholds"], "calibration": thr["details"], "provenance": recs,
         "data_classes": {"synthetic": "simulated with known change points (seeded)",
                          "historical": "real data replayed point in time (what was knowable at each date)",
                          "backtest": "historical simulation of a trading rule with costs",
                          "live": "none: nothing in this terminal is a live signal"}}
    (OUT / "meta.json").write_text(json.dumps(rnd(m), indent=0, allow_nan=False, default=str), encoding="utf-8")


def scan():
    bad = []
    for p in OUT.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".csv"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for rx in BAD:
                mm = rx.search(txt)
                if mm:
                    bad.append(f"{p.relative_to(ROOT)}: {mm.group(0)[:40]}")
    if bad:
        raise SystemExit("privacy scan failed:\n" + "\n".join(bad[:20]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prov = ProvenanceLog(ROOT / "data").latest()
    meta(prov)
    export_monitor(prov)
    export_experiments()
    golden()
    scan()
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"web/data written ({size:.1f} MB), privacy scan passed")


if __name__ == "__main__":
    main()
