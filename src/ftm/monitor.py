"""Company research module: monitor one series for structural change, point in time.

For every series (a company fundamental, an industry indicator, a market statistic) the monitor reports:

1. the observations with the date each became public (``known_at``) and the filing behind it;
2. an estimate of the statistical process (level, noise, autocorrelation, tails) - ``ftm.processes``;
3. online detection, replayed as of each observation's publication: BOCPD (run-length posterior, probability that
   a new regime began within the last w observations) and a self-starting CUSUM as a classical cross-check;
4. hindsight segmentation with all data: Fearnhead's exact Bayesian posterior of change locations and PELT;
5. for every alarm: estimated change date, magnitude with a 90% interval, before/after comparison (Welch t,
   Mann-Whitney, Levene), the classification of ``ftm.alerts`` made when enough data had arrived, and the evidence
   (observations with accession numbers, detector values, a likelihood-ratio test on the local window);
6. for quarterly and annual series, a "time machine" replay: the hindsight segmentation as it would have looked
   with the data available at each past date.

Thresholds come from results/calibration/monitor_thresholds.json (simulated i.i.d. null, target ARL0 by
frequency); nothing is tuned on the real series.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from . import MODEL_VERSION
from .alerts import MEANINGFUL, PENDING, alert_title, classify
from .core.numerics import robust_scale
from .detectors import (BayesianLinearRegression, ConstantHazard, NormalInverseGamma, NormalMeanVarCost,
                        ZeroMeanInverseWishart, bocpd, fearnhead, pelt, penalty, self_starting_cusum)
from .detectors.lrt import single_change_test
from .processes import describe_process

DEFAULT_THRESHOLDS = {   # used only if the calibration file is missing (tests); see scripts/calibrate_monitor.py
    "quarterly": {"mean": 0.5, "cusum_h": 2.5},
    "annual": {"mean": 0.5, "cusum_h": 1.8},
    "monthly": {"mean": 0.5, "ar1": 0.5, "cusum_h": 3.5},
    "weekly": {"mean": 0.5, "ar1": 0.5, "corr": 0.5, "beta": 0.5, "cusum_h": 4.0},
}


def load_metric_config() -> dict:
    with resources.files("ftm").joinpath("config/metrics.yaml").open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_thresholds(path: str | Path | None = None) -> dict:
    p = Path(path) if path else None
    if p is not None and p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["thresholds"]
    return DEFAULT_THRESHOLDS


@dataclass
class SeriesInput:
    entity: str
    metric: str
    dates: pd.DatetimeIndex
    values: np.ndarray                  # (T,) or (T, 2) for corr / beta models
    known_at: pd.DatetimeIndex
    evidence: list | None = None        # per observation: dict with accession numbers etc.
    source: str = ""
    licence: str = "public-domain"
    data_class: str = "historical"
    label: str | None = None
    publish_values: bool = True         # False for vendor-derived inputs (returns are never exported)
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------------
# models and their point-in-time priors (fitted on the burn-in window only)
# ---------------------------------------------------------------------------------------------------------------

def _burn(values, burn_in):
    v = np.asarray(values, dtype=float)
    return v[: max(burn_in, 3)]


def prepare_model(model: str, values: np.ndarray, burn_in: int):
    """Return (observations fed to BOCPD, conjugate model, description of the prior)."""
    if model == "mean":
        tr = _burn(values, burn_in)
        s = max(robust_scale(tr), 1e-6 * max(1.0, float(np.nanmax(np.abs(tr)))))
        m = NormalInverseGamma(mu0=float(np.nanmean(tr)), kappa0=0.05, alpha0=2.0, beta0=s * s)
        return np.asarray(values, dtype=float), m, {"mu0": m.mu0, "kappa0": 0.05, "alpha0": 2.0,
                                                     "prior_noise_sd": s, "fit_on": f"first {len(tr)} observations"}
    if model == "ar1":
        v = np.asarray(values, dtype=float)
        tr = _burn(v, burn_in)
        mu, sd = float(np.mean(tr)), float(np.std(tr)) or 1.0
        z = (v - mu) / sd
        obs = np.column_stack([z[1:], np.ones(z.size - 1), z[:-1]])
        m = BayesianLinearRegression(m0=[0.0, 0.5], V0=np.diag([1.0, 0.25]), alpha0=2.0, beta0=0.5)
        return obs, m, {"standardised_with": {"mean": mu, "sd": sd}, "m0": [0.0, 0.5], "V0": [1.0, 0.25],
                        "alpha0": 2.0, "beta0": 0.5, "fit_on": f"first {len(tr)} observations"}
    if model == "corr":
        X = np.asarray(values, dtype=float)
        tr = X[: max(burn_in, 5)]
        sd = tr.std(axis=0)
        sd[sd == 0] = 1.0
        Z = X / sd
        m = ZeroMeanInverseWishart.from_data(Z[: max(burn_in, 5)], nu0=5.0)
        return Z, m, {"scale_sd": sd.tolist(), "nu0": 5.0, "fit_on": f"first {len(tr)} observations"}
    if model == "beta":
        X = np.asarray(values, dtype=float)          # column 0: y, column 1: benchmark
        tr = X[: max(burn_in, 5)]
        sy, sx = float(tr[:, 0].std()) or 1.0, float(tr[:, 1].std()) or 1.0
        y, x = X[:, 0] / sy, X[:, 1] / sx
        b0 = float(np.polyfit(tr[:, 1] / sx, tr[:, 0] / sy, 1)[0]) if len(tr) > 3 else 0.5
        obs = np.column_stack([y, np.ones_like(x), x])
        m = BayesianLinearRegression(m0=[0.0, b0], V0=np.diag([0.5, 1.0]), alpha0=2.0, beta0=0.5)
        return obs, m, {"scales": [sy, sx], "m0": [0.0, b0], "fit_on": f"first {len(tr)} observations"}
    raise ValueError(model)


# ---------------------------------------------------------------------------------------------------------------
# magnitude and before/after comparison
# ---------------------------------------------------------------------------------------------------------------

def _pair_stat(X, model):
    X = np.asarray(X, dtype=float)
    if len(X) < 3:
        return float("nan")
    if model == "corr":
        return float(np.corrcoef(X[:, 0], X[:, 1])[0, 1])
    b = np.polyfit(X[:, 1], X[:, 0], 1)[0]
    return float(b)


def compare_regimes(before, after, model: str = "mean", noise_sd: float | None = None, level: float = 0.90) -> dict:
    """Before-vs-after statistics, the change with an interval, and tests (only from the given samples)."""
    out = {"n_before": int(len(before)), "n_after": int(len(after))}
    if model in ("corr", "beta"):
        sb, sa = _pair_stat(before, model), _pair_stat(after, model)
        out.update({"stat": "correlation" if model == "corr" else "beta", "before": sb, "after": sa,
                    "change": sa - sb})
        nb, na = len(before), len(after)
        if model == "corr" and nb > 3 and na > 3 and np.isfinite(sa) and np.isfinite(sb):
            zb, za = np.arctanh(np.clip(sb, -0.999, 0.999)), np.arctanh(np.clip(sa, -0.999, 0.999))
            se = np.sqrt(1 / (nb - 3) + 1 / (na - 3))
            q = stats.norm.ppf(0.5 + level / 2)
            out["ci"] = [float(np.tanh(za - q * se) - sb), float(np.tanh(za + q * se) - sb)]
            out["p_value"] = float(2 * stats.norm.sf(abs(za - zb) / se))
        return out
    b = np.asarray(before, dtype=float)
    a = np.asarray(after, dtype=float)
    b, a = b[np.isfinite(b)], a[np.isfinite(a)]

    def desc(x):
        if x.size == 0:
            return {}
        return {"n": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)),
                "sd": float(x.std(ddof=1)) if x.size > 1 else None, "min": float(x.min()), "max": float(x.max())}

    out.update({"before": desc(b), "after": desc(a)})
    if a.size == 0 or b.size == 0:
        return out
    d = float(a.mean() - b.mean())
    q = stats.t.ppf(0.5 + level / 2, df=max(1, min(a.size, b.size) - 1))
    if a.size >= 3 and b.size >= 3:
        se = float(np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
        out["welch_p"] = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
        out["mann_whitney_p"] = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
        out["levene_p"] = float(stats.levene(a, b).pvalue)
    else:
        s = noise_sd if noise_sd else float(np.std(np.r_[a - a.mean(), b - b.mean()]))
        se = float(s * np.sqrt(1 / a.size + 1 / b.size))
        q = stats.norm.ppf(0.5 + level / 2)
    out["change"] = d
    out["ci"] = [d - q * se, d + q * se]
    out["level"] = level
    if noise_sd:
        out["effect_size_noise_sd"] = d / noise_sd
    return out


# ---------------------------------------------------------------------------------------------------------------
# the monitor
# ---------------------------------------------------------------------------------------------------------------

def _iso(d):
    return None if d is None or pd.isna(d) else pd.Timestamp(d).strftime("%Y-%m-%d")


def _clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_clean(x) for x in v]
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return _iso(v)
    return v


def monitor_series(s: SeriesInput, thresholds: dict | None = None, metric_cfg: dict | None = None,
                   replay: bool = True, store_rl: int = 60, lr_mc: int = 400, seed: int = 0) -> dict:
    cfg_all = metric_cfg or load_metric_config()
    mc = cfg_all["metrics"][s.metric]
    fc = cfg_all["frequencies"][mc["freq"]]
    thr_all = (thresholds or DEFAULT_THRESHOLDS)[mc["freq"]]
    model = mc["model"]
    values = np.asarray(s.values, dtype=float)
    ok = np.all(np.isfinite(values), axis=1) if values.ndim == 2 else np.isfinite(values)
    values = values[ok]
    dates = pd.DatetimeIndex(s.dates)[ok]
    published = pd.DatetimeIndex(s.known_at)[ok]
    # A detector processes observations in period order, so observation i can be processed only once it AND every
    # earlier observation are public: the running maximum of publication dates. (In the first XBRL years some
    # quarters were first reported as comparatives in later filings, after the following quarter.)
    known = pd.DatetimeIndex(np.maximum.accumulate(published.values.astype("datetime64[ns]")))
    evidence = [e for e, k in zip(s.evidence, ok) if k] if s.evidence is not None else None
    T = len(values)
    lam, window = float(fc["expected_regime"]), int(fc["window"])
    burn_in, persistence = int(fc["burn_in"]), int(fc["persistence"])
    threshold = float(thr_all.get(model, 0.5))
    res = {"schema": "ftm.monitor-series/1", "model_version": MODEL_VERSION, "entity": s.entity, "metric": s.metric,
           "label": s.label or mc["label"], "unit": mc["unit"], "freq": mc["freq"], "family": mc["family"],
           "model": model, "data_class": s.data_class, "licence": s.licence, "source": s.source, "n": T,
           "materiality": mc["materiality"], "bad_direction": mc.get("bad_direction")}
    if T < burn_in + 3:
        res["status"] = f"too short ({T} observations; {burn_in + 3} needed)"
        return _clean(res)
    scalar = values.ndim == 1
    level_series = values if scalar else None
    # -- process estimate --------------------------------------------------------------------------------------
    hind_cps = np.array([], dtype=int)
    if scalar:
        sc = robust_scale(values)
        fh_model = NormalInverseGamma(mu0=float(np.median(values)), kappa0=0.05, alpha0=2.0, beta0=max(sc, 1e-9) ** 2)
        fh = fearnhead(values, fh_model, p_change=1.0 / lam) if T <= 1500 else None
        pl = pelt(NormalMeanVarCost(eps=1e-12, add=(0.01 * sc) ** 2).fit(values), T, penalty("bic", T, 2), min_size=2)
        hind_cps = fh.map_changepoints if fh is not None else pl.changepoints
        res["process"] = describe_process(values, hind_cps)
        res["hindsight"] = {
            "note": "uses all observations, including those after each change; for comparison only",
            "fearnhead_cp_prob": fh.cp_prob.tolist() if fh is not None else None,
            "fearnhead_map": [int(c) for c in hind_cps],
            "pelt_bic": [int(c) for c in pl.changepoints],
            "segments": _segments(values, hind_cps, dates),
        }
        noise_sd = res["process"].get("within_sd") or sc
    else:
        res["process"] = {"n": T, "note": "pair model: process summarised by the rolling statistic"}
        noise_sd = None
    # -- online BOCPD (point in time) -----------------------------------------------------------------------------
    obs, cm, prior_desc = prepare_model(model, values, burn_in)
    offset = T - len(obs)          # ar1 drops the first observation
    r = bocpd(obs, cm, ConstantHazard(lam), window=window, threshold=threshold, burn_in=max(burn_in - offset, window),
              refractory=window, store_max=min(store_rl, len(obs)), track_params=True)
    al = r.alarms + offset
    loc = r.locations + offset
    pad = lambda a: np.r_[np.full(offset, np.nan), np.asarray(a, dtype=float)]  # noqa: E731
    online = {"cp_prob": pad(r.cp_prob).tolist(), "recent_prob": pad(r.recent_prob).tolist(),
              "map_run_length": pad(r.map_rl).tolist(), "threshold": threshold, "window": window,
              "hazard_lambda": lam, "prior": prior_desc, "model": cm.describe()["name"],
              "log_evidence": r.log_evidence}
    if scalar and model == "mean":
        online["regime_mean"] = pad(r.params.get("mean", np.full(len(obs), np.nan))).tolist()
        online["regime_sd"] = pad(np.sqrt(np.maximum(r.params.get("var", np.full(len(obs), np.nan)), 0))).tolist()
    if T <= 400:
        online["run_length_posterior"] = np.round(np.vstack([np.zeros((offset, r.rl_posterior.shape[1])),
                                                             r.rl_posterior]), 5).tolist()
    res["online"] = online
    # -- classical cross-check: self-starting CUSUM -----------------------------------------------------------------
    if scalar:
        cs = self_starting_cusum(values, k=0.5, h=float(thr_all.get("cusum_h", 4.0)), min_obs=max(3, min(burn_in, 6)))
        res["cusum"] = {"statistic": cs.statistic.tolist(), "alarms": cs.alarms.tolist(), "locations": cs.locations.tolist(),
                        "k": 0.5, "h": float(thr_all.get("cusum_h", 4.0)), "note": "Hawkins self-starting CUSUM, re-baselined after each alarm"}
    # -- alerts ------------------------------------------------------------------------------------------------------
    alerts = []
    prev_loc = 0
    rng = np.random.default_rng(seed)
    for a_t, a_loc in zip(al, loc):
        a_loc = int(max(a_loc, prev_loc + 1))
        t_c = int(max(a_t, a_loc + persistence - 1))
        decided = t_c < T
        t_eval = min(t_c, T - 1)
        before = values[prev_loc:a_loc]
        after = values[a_loc:t_eval + 1]
        if model in ("corr", "beta"):
            mb, ma = _pair_stat(before, model), _pair_stat(after, model)
            cls = classify([0.0], [0.0] * len(after), mc["materiality"], persistence, mc.get("bad_direction"),
                           magnitude=ma - mb, robust_magnitude=ma - mb, check_reversion=False)
            lv_b, lv_a = mb, ma
        else:
            cls = classify(before, after, mc["materiality"], persistence, mc.get("bad_direction"))
            lv_b, lv_a = float(np.mean(before)) if len(before) else None, float(np.mean(after)) if len(after) else None
        if not decided and cls.label != PENDING:
            cls.label = PENDING
            cls.reasons.insert(0, "decision date not reached yet")
        cmp_ = compare_regimes(before, after, model, noise_sd)
        ev = {"detector": {"bocpd_recent_prob": float(r.recent_prob[a_t - offset]),
                           "bocpd_map_run_length": int(r.map_rl[a_t - offset]),
                           "bocpd_threshold": threshold,
                           "lagged_cp_prob": float(r.rl_posterior[a_t - offset, min(a_t - a_loc, r.rl_posterior.shape[1] - 1)])}}
        if scalar and "cusum" in res:
            near = [int(x) for x in res["cusum"]["alarms"] if abs(x - a_t) <= max(2, window)]
            ev["detector"]["cusum_alarm_nearby"] = near
            win = values[prev_loc:t_eval + 1]
            if len(win) >= 8:
                lr = single_change_test(win, "mean", trim=0.1, n_mc=lr_mc, rng=rng)
                ev["likelihood_ratio_test"] = {"window": [_iso(dates[prev_loc]), _iso(dates[t_eval])],
                                               "statistic": lr["statistic"], "p_value": lr["p_value"],
                                               "tau": _iso(dates[prev_loc + lr["tau"]]) if prev_loc + lr["tau"] < T else None}
            fhp = res["hindsight"]["fearnhead_cp_prob"]
            if fhp is not None:
                lo, hi = max(1, a_loc - 1), min(T - 1, a_loc + 1)
                ev["hindsight_cp_prob_pm1"] = float(min(1.0, np.sum(fhp[lo:hi + 1])))
        if s.publish_values and scalar:
            idx = list(range(max(prev_loc, a_loc - 4), min(T, t_eval + 1)))
            ev["observations"] = [{"date": _iso(dates[i]), "value": float(values[i]), "known_at": _iso(published[i]),
                                   "regime": "after" if i >= a_loc else "before",
                                   **({"filing": evidence[i]} if evidence is not None else {})} for i in idx]
        alerts.append({"id": f"{s.entity}:{s.metric}:{_iso(dates[a_loc])}",
                       "alert": mc["alert"], "title": alert_title(mc["alert"], cls, mc["unit"], lv_b, lv_a),
                       "change_date": _iso(dates[a_loc]), "alarm_date": _iso(dates[a_t]),
                       "alarm_known_at": _iso(known[a_t]), "decision_known_at": _iso(known[t_c]) if decided else None,
                       "delay_obs": int(a_t - a_loc), "classification": cls.to_dict(), "comparison": cmp_,
                       "evidence": ev, "data_class": s.data_class})
        prev_loc = a_loc
    res["alerts"] = alerts
    # -- current regime -----------------------------------------------------------------------------------------------
    cur_start = int(T - 1 - (r.map_rl[-1]))
    res["current"] = {"regime_start": _iso(dates[min(max(cur_start, 0), T - 1)]),
                      "regime_length": int(r.map_rl[-1]) + 1,
                      "p_change_recent": float(r.recent_prob[-1]),
                      "as_of": _iso(known[-1])}
    if alerts:
        last = alerts[-1]
        res["current"]["latest_alert"] = last["id"]
    if scalar and len(hind_cps):
        c = int(hind_cps[-1])
        p = int(hind_cps[-2]) if len(hind_cps) > 1 else 0
        res["current"]["latest_hindsight_change"] = {"date": _iso(dates[c]),
                                                     "comparison": compare_regimes(values[p:c], values[c:], "mean", noise_sd)}
    # -- observations (public-domain inputs only) ---------------------------------------------------------------------
    if s.publish_values and scalar:
        res["observations"] = [{"date": _iso(d), "value": float(v), "known_at": _iso(k),
                                **({"filing": evidence[i]} if evidence is not None else {})}
                               for i, (d, v, k) in enumerate(zip(dates, values, published))]
    else:
        res["observations"] = [{"date": _iso(d), "known_at": _iso(k)} for d, k in zip(dates, published)]
        if scalar:
            res["derived_values"] = [float(v) for v in values]
    res["known_at_note"] = ("observations[].known_at = the value's own publication date; top-level known_at = date by "
                            "which it and every earlier observation were public (when an in-order detector can use it)")
    # -- time machine replay (quarterly / annual) ---------------------------------------------------------------------
    if replay and scalar and T <= 120:
        steps = []
        for k in range(burn_in, T):
            sub = values[: k + 1]
            sc_k = robust_scale(sub)
            m_k = NormalInverseGamma(mu0=float(np.median(sub)), kappa0=0.05, alpha0=2.0, beta0=max(sc_k, 1e-9) ** 2)
            f_k = fearnhead(sub, m_k, p_change=1.0 / lam)
            steps.append({"step": k, "known_at": _iso(known[k]), "map_changepoints": [int(c) for c in f_k.map_changepoints],
                          "alarms_so_far": [int(a) for a in al if a <= k]})
        res["replay"] = steps
    res["dates"] = [_iso(d) for d in dates]
    res["known_at"] = [_iso(k) for k in known]
    return _clean(res)


def _segments(values, cps, dates):
    edges = [0] + [int(c) for c in cps] + [len(values)]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = values[a:b]
        out.append({"start": _iso(dates[a]), "end": _iso(dates[b - 1]), "n": int(b - a), "mean": float(np.mean(seg)),
                    "sd": float(np.std(seg, ddof=1)) if b - a > 1 else None})
    return out


def summarise_alerts(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        for a in r.get("alerts", []):
            c = a["classification"]
            rows.append({"entity": r["entity"], "metric": r["metric"], "change_date": a["change_date"],
                         "alarm_known_at": a["alarm_known_at"], "decision_known_at": a["decision_known_at"],
                         "label": c["label"], "assessment": c["assessment"], "magnitude": c["magnitude"],
                         "materiality": c["materiality"], "title": a["title"], "data_class": a["data_class"],
                         "meaningful": c["label"] == MEANINGFUL})
    return pd.DataFrame(rows)
