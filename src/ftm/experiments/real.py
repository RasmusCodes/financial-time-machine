"""Real-data experiments R1-R3 (pre-registered in docs/PREREGISTRATION.md)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ..data import market as mkt
from ..detectors import ConstantHazard, ZeroMeanInverseWishart, ZeroMeanNormalIG, bocpd, select_hazard_by_evidence
from ..evaluation import wilson_ci
from ..monitor import load_metric_config
from .common import ROOT, ExperimentRecord, verdict

FUND = ["revenue_yoy", "gross_margin", "operating_margin", "capex_to_revenue", "cfo_to_revenue", "cash_conversion_cycle",
        "inventory_days", "rpo_yoy"]


def _load_series(mon_dir: Path, metrics=None):
    idx = json.loads((mon_dir / "index.json").read_text(encoding="utf-8"))
    out = []
    for s in idx["series"]:
        if metrics and s["metric"] not in metrics:
            continue
        if s.get("status", "ok") != "ok":
            continue
        out.append(json.loads((mon_dir / s["file"]).read_text(encoding="utf-8")))
    return out


# ---------------------------------------------------------------------------------------------------------------
# R1: persistence of fundamental alerts
# ---------------------------------------------------------------------------------------------------------------

def run_r1(mon_dir: Path | None = None):
    mon_dir = mon_dir or ROOT / "results" / "monitor"
    cfg = load_metric_config()
    persistence = int(cfg["frequencies"]["quarterly"]["persistence"])
    rows, base_rows, delay_rows = [], [], []
    for r in _load_series(mon_dir, FUND):
        dates = r["dates"]
        v = np.array([o["value"] for o in r["observations"]], dtype=float)
        mat = float(r["materiality"])
        pos = {d: i for i, d in enumerate(dates)}
        for a in r["alerts"]:
            lab = a["classification"]["label"]
            if lab == "pending":
                continue
            loc, at = pos[a["change_date"]], pos[a["alarm_date"]]
            t_c = max(at, loc + persistence - 1)
            fut = v[t_c + 1: t_c + 5]
            before_mean = a["comparison"].get("before", {}).get("mean")
            row = {"entity": r["entity"], "metric": r["metric"], "change_date": a["change_date"],
                   "decision_known_at": a["decision_known_at"], "label": lab, "magnitude": a["classification"]["magnitude"],
                   "materiality": mat, "before_mean": before_mean, "n_future": int(fut.size)}
            if fut.size == 4 and before_mean is not None:
                move = float(fut.mean() - before_mean)
                row["future_mean"] = float(fut.mean())
                row["confirmed"] = bool(np.sign(move) == np.sign(row["magnitude"]) and abs(move) >= mat)
            rows.append(row)
        for t in range(8, v.size - 4):
            base_rows.append({"entity": r["entity"], "metric": r["metric"],
                              "material_move": bool(abs(v[t + 1:t + 5].mean() - v[t - 7:t + 1].mean()) >= mat)})
        # online detection delay against the hindsight (full-sample) segmentation
        hcp = r["hindsight"]["fearnhead_map"]
        al = [(pos[a["change_date"]], pos[a["alarm_date"]]) for a in r["alerts"]]
        for c in hcp:
            hits = [(loc, at) for loc, at in al if abs(loc - c) <= 2]
            delay_rows.append({"entity": r["entity"], "metric": r["metric"], "hindsight_change": dates[c],
                               "detected_online": bool(hits), "delay_quarters": (hits[0][1] - c) if hits else np.nan})
    t = pd.DataFrame(rows)
    ev = t[t["n_future"] == 4].copy()
    base = pd.DataFrame(base_rows)
    dl = pd.DataFrame(delay_rows)
    m = ev[ev.label == "economically_meaningful"]
    a = ev[ev.label == "statistical_anomaly"]
    km, nm = int(m.confirmed.sum()), int(len(m))
    ka, na = int(a.confirmed.sum()), int(len(a))
    p0 = float(base.material_move.mean())
    fisher = stats.fisher_exact([[km, nm - km], [ka, na - ka]], alternative="greater") if nm and na else (np.nan, np.nan)
    binom = stats.binomtest(km, nm, p0, alternative="greater") if nm else None
    p13, p14 = float(fisher[1]), float(binom.pvalue) if binom else np.nan
    by_metric = ev.groupby(["metric", "label"]).agg(n=("confirmed", "size"), confirmed=("confirmed", "mean")).reset_index()
    rates = {"meaningful": km / nm if nm else np.nan, "anomaly": ka / na if na else np.nan, "base_rate_two_sided": p0}
    v = [verdict("H13", "Meaningful alerts are confirmed more often than statistical anomalies (Fisher, one-sided)", p13 < 0.05,
                 f"meaningful {km}/{nm} = {rates['meaningful']:.2f} (95% CI {wilson_ci(km, nm)[0]:.2f}-{wilson_ci(km, nm)[1]:.2f}); "
                 f"anomaly {ka}/{na} = {rates['anomaly']:.2f}; p = {p13:.4f}"),
         verdict("H14", "Meaningful alerts are confirmed more often than the unconditional rate of material moves", p14 < 0.05,
                 f"{km}/{nm} = {rates['meaningful']:.2f} vs base rate {p0:.2f} (two-sided material moves, "
                 f"{len(base)} company-quarters); binomial p = {p14:.4g}")]
    dsum = dl.groupby("metric").agg(hindsight_changes=("detected_online", "size"), detected_share=("detected_online", "mean"),
                                    median_delay=("delay_quarters", "median"), mean_delay=("delay_quarters", "mean")).reset_index()
    rec = ExperimentRecord("R1-fundamental-alerts", "Do economically meaningful alerts on company fundamentals persist?",
                           "historical", settings={"metrics": FUND, "confirmation_window_quarters": 4, "persistence": persistence,
                                                   "companies": sorted(t.entity.unique().tolist())},
                           seeds={}, data=[{"dataset": "results/monitor (SEC XBRL company facts, point in time)",
                                            "licence": "public-domain"}])
    rec.write({"confirmation_rate": rates, "p_values": {"H13": p13, "H14": p14}, "n_alerts_evaluable": int(len(ev))},
              {"alerts": t, "by_metric": by_metric, "delays_vs_hindsight": dl, "delay_summary": dsum}, v)
    return rec.exp_id, {"H13": p13, "H14": p14}


# ---------------------------------------------------------------------------------------------------------------
# R2: volatility forecasting and volatility targeting on SPY
# ---------------------------------------------------------------------------------------------------------------

def _qlike(h, r2):
    return np.log(h) + r2 / h


def dm_test(d, lags: int = 5):
    """Diebold-Mariano: mean of the loss differential over its Newey-West standard error."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    u = d - d.mean()
    s = u @ u / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        s += 2 * w * (u[k:] @ u[:-k]) / n
    se = np.sqrt(s / n)
    tstat = d.mean() / se
    return {"mean_diff": float(d.mean()), "t": float(tstat), "p_less": float(stats.norm.cdf(tstat)),
            "p_greater": float(stats.norm.sf(tstat)), "n": int(n)}


def garch_fit(r):
    """Gaussian GARCH(1,1) by maximum likelihood with variance targeting: omega = var(r) (1 - alpha - beta).

    Targeting fixes the unconditional variance at the sample variance, so the optimiser searches only (alpha, beta),
    two parameters on the same scale. Returns (omega, alpha, beta).
    """
    r = np.asarray(r, dtype=float)
    v0 = r.var()
    r2 = r ** 2

    def nll(p):
        a, b = p
        if a < 0 or b < 0 or a + b >= 0.9999:
            return 1e12
        w = v0 * (1 - a - b)
        h = np.empty_like(r)
        h[0] = v0
        for t in range(1, r.size):
            h[t] = w + a * r2[t - 1] + b * h[t - 1]
        return 0.5 * np.sum(np.log(h) + r2 / h)

    res = optimize.minimize(nll, [0.08, 0.9], method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-8, "fatol": 1e-8})
    a, b = res.x
    return np.array([v0 * (1 - a - b), a, b])


def garch_filter(r, params, v0):
    w, a, b = params
    h = np.empty(r.size)
    h[0] = v0
    for t in range(1, r.size):
        h[t] = w + a * r[t - 1] ** 2 + b * h[t - 1]
    return h


def stationary_bootstrap_idx(n, mean_block, rng):
    idx = np.empty(n, dtype=int)
    p = 1.0 / mean_block
    i = rng.integers(n)
    for t in range(n):
        if t > 0 and rng.random() < p:
            i = rng.integers(n)
        idx[t] = i
        i = (i + 1) % n
    return idx


def run_r2(data_dir: Path | None = None, n_boot: int = 2000):
    data_dir = data_dir or ROOT / "data"
    md = pd.read_parquet(data_dir / "processed" / "market_daily.parquet")
    spy = md[md.symbol == "SPY"].sort_values("date")
    r = mkt.daily_returns(spy)
    simple = np.exp(r) - 1.0
    dates = r.index
    train = dates < pd.Timestamp("2008-01-01")
    val = (dates >= pd.Timestamp("2008-01-01")) & (dates < pd.Timestamp("2016-01-01"))
    test = dates >= pd.Timestamp("2016-01-01")
    x = r.to_numpy()
    # BOCPD: hazard by model evidence on train only; prior from the first 250 days
    prior = lambda: ZeroMeanNormalIG.from_data(x[:250], alpha0=2.0)  # noqa: E731
    lams = [50, 100, 250, 500, 1000, 2500]
    best_lam, ev = select_hazard_by_evidence(x[train], prior, lams, window=5)
    res = bocpd(x, prior(), ConstantHazard(best_lam), window=5, threshold=None, track_params=False, store_max=2,
                max_runs=600)
    h_b = res.pred_var
    # baselines
    v0 = float(np.mean(x[:63] ** 2))
    h_e = np.empty_like(x)
    h_e[0] = v0
    for t in range(1, x.size):
        h_e[t] = 0.94 * h_e[t - 1] + 0.06 * x[t - 1] ** 2
    r2s = pd.Series(x ** 2, index=dates)
    h_21 = r2s.shift(1).rolling(21).mean().to_numpy()
    h_63 = r2s.shift(1).rolling(63).mean().to_numpy()
    gp = garch_fit(x[train])
    h_g = garch_filter(x, gp, v0)
    fc = {"bocpd": h_b, "ewma_0.94": h_e, "rolling_21": h_21, "rolling_63": h_63, "garch_11": h_g}
    rows = []
    for name, h in fc.items():
        for per, mask in (("train", train), ("validation", val), ("test", test)):
            ok = mask & np.isfinite(h) & (h > 0)
            rows.append({"forecaster": name, "period": per, "qlike": float(np.mean(_qlike(h[ok], x[ok] ** 2))),
                         "mse_x1e8": float(np.mean((h[ok] - x[ok] ** 2) ** 2) * 1e8), "n": int(ok.sum())})
    loss = pd.DataFrame(rows)
    okt = test & np.isfinite(h_b) & np.isfinite(h_e)
    dm = dm_test(_qlike(h_b[okt], x[okt] ** 2) - _qlike(h_e[okt], x[okt] ** 2), lags=5)
    dm_rows = [{"comparison": "bocpd - ewma", **dm}]
    for other in ("rolling_21", "rolling_63", "garch_11"):
        h = fc[other]
        ok2 = test & np.isfinite(h) & np.isfinite(h_b)
        dm_rows.append({"comparison": f"bocpd - {other}", **dm_test(_qlike(h_b[ok2], x[ok2] ** 2) - _qlike(h[ok2], x[ok2] ** 2))})
    # volatility targeting: weekly rebalancing at Friday closes, weight = min(12% / vol forecast, 1), 2 bp per turnover
    wk_end = (pd.Series(dates, index=dates).groupby(dates.to_period("W-FRI")).transform("max") == dates).to_numpy()
    strat_rows, daily = [], {}
    for name in ["buy_and_hold"] + list(fc):
        w = np.ones(x.size)
        if name != "buy_and_hold":
            h = fc[name]
            target = np.minimum(0.12 / np.sqrt(252 * np.where(np.isfinite(h) & (h > 0), h, np.nan)), 1.0)
            target = pd.Series(target, index=dates).ffill().fillna(1.0).to_numpy()
            cur = 1.0
            for t in range(x.size):
                w[t] = cur                       # weight held during day t (set at an earlier close)
                if wk_end[t]:
                    # forecast for day t+1 is made at the close of day t: use h[t+1] (built from data up to t)
                    cur = target[t + 1] if t + 1 < x.size else cur
        turn = np.abs(np.diff(np.r_[1.0, w]))
        net = w * simple.to_numpy() - 0.0002 * turn
        daily[name] = net
        for per, mask in (("validation", val), ("test", test)):
            rr = net[mask]
            eq = np.cumprod(1 + rr)
            dd = float(np.min(eq / np.maximum.accumulate(eq) - 1))
            strat_rows.append({"strategy": name, "period": per, "ann_return": float(np.mean(rr) * 252),
                               "ann_vol": float(np.std(rr, ddof=1) * np.sqrt(252)),
                               "sharpe": float(np.mean(rr) / np.std(rr, ddof=1) * np.sqrt(252)),
                               "max_drawdown": dd, "avg_weight": float(np.mean(w[mask])),
                               "turnover_per_year": float(np.sum(turn[mask]) / (mask.sum() / 252))})
    strat = pd.DataFrame(strat_rows)
    rng = np.random.default_rng(20261129)
    a, b = daily["bocpd"][test], daily["ewma_0.94"][test]
    sh = lambda z: np.mean(z) / np.std(z, ddof=1) * np.sqrt(252)  # noqa: E731
    obs_diff = sh(a) - sh(b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = stationary_bootstrap_idx(a.size, 20, rng)
        diffs[i] = sh(a[idx]) - sh(b[idx])
    p16 = float(np.mean(diffs <= 0))
    lt = loss[loss.period == "test"].set_index("forecaster")
    st = strat[strat.period == "test"].set_index("strategy")
    v = [verdict("H15", "BOCPD one-day QLIKE below EWMA on the test period (DM one-sided p < 0.05)", dm["p_less"] < 0.05,
                 f"QLIKE BOCPD {lt.loc['bocpd', 'qlike']:.4f} vs EWMA {lt.loc['ewma_0.94', 'qlike']:.4f}; DM t = {dm['t']:.2f}, "
                 f"p = {dm['p_less']:.3f}; hazard chosen on 1993-2007: 1/{best_lam}"),
         verdict("H16", "BOCPD volatility targeting has a higher net Sharpe than EWMA targeting (test, bootstrap p < 0.05)",
                 p16 < 0.05, f"net Sharpe BOCPD {st.loc['bocpd', 'sharpe']:.3f} vs EWMA {st.loc['ewma_0.94', 'sharpe']:.3f} "
                 f"(buy and hold {st.loc['buy_and_hold', 'sharpe']:.3f}); difference {obs_diff:+.3f}, bootstrap p = {p16:.3f}")]
    rec = ExperimentRecord("R2-spy-volatility", "Volatility regimes in a systematic setting (SPY): forecasts and targeting",
                           "backtest", settings={"train": "1993-2007", "validation": "2008-2015", "test": "2016-2026-11",
                                                 "hazard_grid": lams, "chosen_lambda": best_lam, "garch_params": gp.tolist(),
                                                 "target_vol": 0.12, "max_weight": 1.0, "cost_bp_per_turnover": 2,
                                                 "rebalance": "weekly (Friday close)", "cash_return": 0.0,
                                                 "bootstrap": {"kind": "stationary", "mean_block_days": 20, "draws": n_boot}},
                           seeds={"master": 20261129},
                           data=[{"dataset": "yahoo.daily.SPY", "licence": "vendor-derived-only",
                                  "note": "prices not redistributed; only forecasts' losses and strategy statistics"}])
    rec.write({"evidence_by_lambda": ev, "dm_bocpd_vs_ewma": dm, "sharpe_diff_bocpd_minus_ewma": obs_diff, "p_H16": p16},
              {"forecast_losses": loss, "dm_tests": pd.DataFrame(dm_rows), "vol_targeting": strat}, v)
    return rec.exp_id, {"H15": dm["p_less"], "H16": p16}


# ---------------------------------------------------------------------------------------------------------------
# R3: stock-bond correlation regimes
# ---------------------------------------------------------------------------------------------------------------

def _gauss2_logpdf(X, S):
    det = S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] ** 2
    inv00, inv11, inv01 = S[:, 1, 1] / det, S[:, 0, 0] / det, -S[:, 0, 1] / det
    q = inv00 * X[:, 0] ** 2 + inv11 * X[:, 1] ** 2 + 2 * inv01 * X[:, 0] * X[:, 1]
    return -np.log(2 * np.pi) - 0.5 * np.log(det) - 0.5 * q


def run_r3(data_dir: Path | None = None, mon_dir: Path | None = None):
    data_dir = data_dir or ROOT / "data"
    mon_dir = mon_dir or ROOT / "results" / "monitor"
    md = pd.read_parquet(data_dir / "processed" / "market_daily.parquet")
    spy = md[md.symbol == "SPY"].sort_values("date")
    ty = pd.read_parquet(data_dir / "processed" / "treasury_10y.parquet").set_index("date")["y10"]
    ra = mkt.weekly_returns(spy)
    dy = ty.resample("W-FRI").last().dropna().diff().dropna()
    j = pd.concat([ra.rename("eq"), dy.rename("dy")], axis=1).dropna()
    X = j.to_numpy()
    wk = j.index
    burn = 52
    sd = X[:burn].std(axis=0)
    Z = X / sd                                  # scale fixed from the first year only
    m = ZeroMeanInverseWishart.from_data(Z[:burn], nu0=5.0)
    res = bocpd(Z, m, ConstantHazard(104.0), window=26, threshold=None, track_params=True, store_max=2)
    lp_b = res.log_pred
    # rolling 52-week and EWMA Gaussian covariance forecasts (zero mean), made before each week
    S_roll = np.full((len(Z), 2, 2), np.nan)
    S_ew = np.full((len(Z), 2, 2), np.nan)
    S = np.cov(Z[:burn].T)
    for t in range(len(Z)):
        if t >= 52:
            W = Z[t - 52:t]
            S_roll[t] = W.T @ W / 52
        S_ew[t] = S
        S = 0.97 * S + 0.03 * np.outer(Z[t], Z[t])
    test = wk >= pd.Timestamp("2016-01-01")
    ok = test & np.isfinite(S_roll[:, 0, 0])
    lp_r = _gauss2_logpdf(Z[ok], S_roll[ok])
    lp_e = _gauss2_logpdf(Z[test], S_ew[test])
    dm_r = dm_test(lp_b[ok] - lp_r, lags=4)
    dm_e = dm_test(lp_b[test] - lp_e, lags=4)
    scores = pd.DataFrame([{"model": "bocpd_inverse_wishart", "mean_log_score": float(np.mean(lp_b[test]))},
                           {"model": "rolling_52w_gaussian", "mean_log_score": float(np.mean(lp_r))},
                           {"model": "ewma_0.97_gaussian", "mean_log_score": float(np.mean(lp_e))}])
    corr = pd.Series(res.params.get("corr_01"), index=wk)
    roll26 = j["eq"].rolling(26).corr(j["dy"])
    sign_changes = roll26.dropna()
    sc = sign_changes[np.sign(sign_changes).diff().fillna(0) != 0]
    mon = json.loads((mon_dir / "series" / "MARKET__stock_bond_corr.json").read_text(encoding="utf-8"))
    regimes = pd.DataFrame([{"change_date": a["change_date"], "alarm_date": a["alarm_date"], "label": a["classification"]["label"],
                             "corr_before": a["comparison"].get("before"), "corr_after": a["comparison"].get("after")}
                            for a in mon["alerts"]])
    v = [verdict("H17", "BOCPD (Inverse-Wishart) one-week predictive log score beats a rolling 52-week Gaussian (test)",
                 dm_r["p_greater"] < 0.05, f"mean log score BOCPD {np.mean(lp_b[test]):.4f} vs rolling {np.mean(lp_r):.4f} "
                 f"(EWMA {np.mean(lp_e):.4f}); DM t = {dm_r['t']:.2f}, p = {dm_r['p_greater']:.4f}")]
    rec = ExperimentRecord("R3-stock-bond-correlation", "Stock-bond correlation regimes: detection and density forecasts",
                           "historical", settings={"frequency": "weekly", "test": "2016-2026-11", "hazard": "1/104",
                                                   "prior": "Inverse-Wishart nu0=5 fitted on the first 52 weeks",
                                                   "scaling": "each series divided by its first-52-week sd"},
                           data=[{"dataset": "yahoo.daily.SPY", "licence": "vendor-derived-only"},
                                 {"dataset": "treasury.par_curve", "licence": "public-domain"}])
    rec.write({"dm_vs_rolling": dm_r, "dm_vs_ewma": dm_e},
              {"log_scores": scores, "bocpd_regimes": regimes,
               "rolling26_sign_changes": pd.DataFrame({"week": sc.index.strftime("%Y-%m-%d"), "corr": sc.values.round(3)}),
               "posterior_corr_weekly": pd.DataFrame({"week": wk.strftime("%Y-%m-%d"), "bocpd_corr": np.round(corr.values, 4),
                                                      "rolling26_corr": np.round(roll26.values, 4)})}, v)
    return rec.exp_id, {"H17": dm_r["p_greater"]}
