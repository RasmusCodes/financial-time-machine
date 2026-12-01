"""Post-hoc (exploratory) checks added after the registered results were read. Not hypothesis tests.

X1  R1 baseline: is the change-point machinery needed, or does a naive two-window rule find changes that persist
    just as often? Naive rule at each quarter t: flag when the mean of the last 2 quarters differs from the mean of
    the 8 before them by at least the materiality threshold (refractory 4 quarters). Confirmation uses the same
    criterion as R1 (next 4 quarters' mean vs the "before" mean, same direction).
X2  R3 source of the gain: does BOCPD's better log score come from detecting regimes, or from the Student-t
    predictive's fatter tails? Compare with the same Inverse-Wishart model run with a negligible hazard (expected
    regime length 10^7 weeks, i.e. one regime), and with a rolling 52-week Student-t predictive.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..core.numerics import mvt_logpdf
from ..data import market as mkt
from ..detectors import ConstantHazard, ZeroMeanInverseWishart, bocpd
from ..evaluation import wilson_ci
from .common import ROOT, ExperimentRecord
from .real import FUND, _load_series, dm_test


def run_x1(mon_dir: Path | None = None):
    mon_dir = mon_dir or ROOT / "results" / "monitor"
    r1 = pd.read_csv(ROOT / "results" / "experiments" / "R1-fundamental-alerts" / "alerts.csv")
    rows = []
    for r in _load_series(mon_dir, FUND):
        v = np.array([o["value"] for o in r["observations"]], dtype=float)
        mat = float(r["materiality"])
        last = -10
        for t in range(9, v.size):
            if t - last < 4:
                continue
            recent, prev = v[t - 1:t + 1].mean(), v[t - 9:t - 1].mean()
            d = recent - prev
            if abs(d) < mat:
                continue
            last = t
            fut = v[t + 1:t + 5]
            row = {"entity": r["entity"], "metric": r["metric"], "date": r["dates"][t], "magnitude": d, "n_future": fut.size}
            if fut.size == 4:
                move = fut.mean() - prev
                row["confirmed"] = bool(np.sign(move) == np.sign(d) and abs(move) >= mat)
            rows.append(row)
    t = pd.DataFrame(rows)
    ev = t[t.n_future == 4]
    k, n = int(ev.confirmed.sum()), len(ev)
    m = r1[(r1.n_future == 4) & (r1.label == "economically_meaningful")]
    km, nm = int(m.confirmed.sum()), len(m)
    fisher = stats.fisher_exact([[km, nm - km], [k, n - k]], alternative="two-sided")
    lo, hi = wilson_ci(k, n)
    los, his = wilson_ci(km, nm)
    summary = pd.DataFrame([
        {"rule": "monitor: economically meaningful alerts", "flags": nm, "confirmed": km, "rate": km / nm,
         "ci_lo": los, "ci_hi": his},
        {"rule": "naive: last 2 quarters vs previous 8, materiality", "flags": n, "confirmed": k, "rate": k / n,
         "ci_lo": lo, "ci_hi": hi}])
    rec = ExperimentRecord("X1-naive-rule-baseline", "Post hoc: naive two-window rule as a baseline for R1", "historical",
                           settings={"recent_quarters": 2, "previous_quarters": 8, "refractory": 4,
                                     "confirmation": "same as R1", "status": "exploratory, added after reading R1"})
    rec.write({"rate_monitor": km / nm, "rate_naive": k / n, "fisher_two_sided_p": float(fisher[1]),
               "flags_monitor": nm, "flags_naive": n}, {"summary": summary, "naive_flags": t}, [],
              notes="Exploratory (post hoc). Not part of the pre-registration.")
    return summary, float(fisher[1])


def run_x2(data_dir: Path | None = None):
    data_dir = data_dir or ROOT / "data"
    md = pd.read_parquet(data_dir / "processed" / "market_daily.parquet")
    spy = md[md.symbol == "SPY"].sort_values("date")
    ty = pd.read_parquet(data_dir / "processed" / "treasury_10y.parquet").set_index("date")["y10"]
    j = pd.concat([mkt.weekly_returns(spy).rename("eq"), ty.resample("W-FRI").last().dropna().diff().dropna().rename("dy")],
                  axis=1).dropna()
    X = j.to_numpy()
    Z = X / X[:52].std(axis=0)
    test = j.index >= pd.Timestamp("2016-01-01")
    out = {}
    for name, lam in (("bocpd_hazard_1_104", 104.0), ("one_regime_hazard_1e-7", 1e7)):
        m = ZeroMeanInverseWishart.from_data(Z[:52], nu0=5.0)
        r = bocpd(Z, m, ConstantHazard(lam), window=26, threshold=None, track_params=False, store_max=2)
        out[name] = r.log_pred
    # rolling 52-week Student-t predictive: Inverse-Wishart posterior from the last 52 weeks only
    lp_t = np.full(len(Z), np.nan)
    for t in range(52, len(Z)):
        W = Z[t - 52:t]
        nu = 5.0 + 52
        Psi = np.cov(Z[:52].T) * (5.0 - 2 - 1) + W.T @ W
        df = nu - 2 + 1
        lp_t[t] = mvt_logpdf(Z[t], np.array([df]), (Psi / df)[None, :, :])[0]
    out["rolling_52w_student_t"] = lp_t
    rows = [{"model": k, "mean_log_score_test": float(np.nanmean(v[test]))} for k, v in out.items()]
    dm1 = dm_test(out["bocpd_hazard_1_104"][test] - out["one_regime_hazard_1e-7"][test], lags=4)
    ok = test & np.isfinite(lp_t)
    dm2 = dm_test(out["bocpd_hazard_1_104"][ok] - lp_t[ok], lags=4)
    rec = ExperimentRecord("X2-tails-vs-regimes", "Post hoc: does R3's gain come from regimes or from fat tails?", "historical",
                           settings={"test": "2016-2026-11", "status": "exploratory, added after reading R3"},
                           data=[{"dataset": "yahoo.daily.SPY", "licence": "vendor-derived-only"},
                                 {"dataset": "treasury.par_curve", "licence": "public-domain"}])
    tab = pd.DataFrame(rows)
    rec.write({"dm_bocpd_vs_one_regime": dm1, "dm_bocpd_vs_rolling_t": dm2}, {"log_scores": tab}, [],
              notes="Exploratory (post hoc). Not part of the pre-registration.")
    return tab, dm1, dm2


if __name__ == "__main__":
    print(run_x1())
    print(run_x2())
