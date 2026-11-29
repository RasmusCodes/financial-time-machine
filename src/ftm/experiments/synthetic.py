"""Synthetic experiments E1-E8 (designs and hypotheses in docs/PREREGISTRATION.md).

Every task below is a module-level function of plain arguments, so it runs in worker processes; detectors and
data generators are rebuilt by name inside the worker.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.numerics import mad, robust_scale
from ..detectors import (GaussianHSMM, NormalInverseGamma, NormalMeanCost, binary_segmentation, fearnhead, pelt,
                         penalty)
from ..evaluation import covering, hausdorff, match_offline, match_online
from ..simulate import random_piecewise, unit_noise
from .common import (ExperimentRecord, bocpd_spec, calibrate_spec, cusum_oracle_spec, cusum_selfstart_spec, glr_spec,
                     logsq, page_hinkley_spec, pmap, rolling_z_spec, running_max, shiryaev_roberts_spec,
                     two_window_pair_spec, two_window_spec, verdict)

CAL_SEED = 1_000_000
EVAL_SEED = 2_000_000


# ---------------------------------------------------------------------------------------------------------------
# input transforms (robust variants)
# ---------------------------------------------------------------------------------------------------------------

def huber_transform(x, burn=50, c=3.0, loc_window=15):
    """Clip each point to c robust sd around the median of the previous ``loc_window`` points (scale from burn-in)."""
    x = np.asarray(x, dtype=float)
    s = mad(x[:burn]) or float(np.std(x[:burn]))
    out = x.copy()
    for t in range(1, x.size):
        loc = np.median(x[max(0, t - loc_window):t])
        out[t] = loc + s * np.clip((x[t] - loc) / s, -c, c)
    return out


def prewhiten_transform(x, burn=100):
    """e_t = x_t - phi x_{t-1} - (1 - phi) mu with phi, mu estimated on the first ``burn`` points only."""
    x = np.asarray(x, dtype=float)
    tr = x[:burn]
    mu = float(tr.mean())
    y = tr - mu
    phi = float(y[1:] @ y[:-1] / max(y[:-1] @ y[:-1], 1e-12))
    e = np.empty_like(x)
    e[0] = x[0]
    e[1:] = x[1:] - phi * x[:-1] - (1 - phi) * mu
    return e


TRANSFORMS = {"huber": huber_transform, "prewhiten": prewhiten_transform}


def _wrap(spec, tname):
    f = TRANSFORMS[tname]
    base_stat, base_alarms = spec.stat, spec.alarms
    spec.stat = lambda x: base_stat(f(x))
    spec.alarms = lambda x, h: base_alarms(f(x), h)
    spec.name = f"{spec.name}_{tname}"
    if tname == "prewhiten":
        spec.start = max(spec.start, 100)
    return spec


SPECS = {
    "bocpd": lambda **kw: bocpd_spec("mean", **kw),
    # Amendment 1 (post hoc, see docs/PREREGISTRATION.md): longer alarm window
    "bocpd_w50": lambda **kw: bocpd_spec("mean", window=50, **kw),
    "bocpd_var_w50": lambda **kw: bocpd_spec("var", window=50, **kw),
    "bocpd_corr_w50": lambda **kw: bocpd_spec("corr", window=50, **kw),
    "bocpd_beta_w50": lambda **kw: bocpd_spec("beta", window=50, **kw),
    "cusum_oracle": cusum_oracle_spec,
    "shiryaev_roberts": shiryaev_roberts_spec,
    "cusum_selfstart": cusum_selfstart_spec,
    "glr_selfstart": lambda **kw: glr_spec(selfstart=True, **kw),
    "page_hinkley": page_hinkley_spec,
    "rolling_z": rolling_z_spec,
    "two_window_mean": lambda **kw: two_window_spec(family="mean", **kw),
    "bocpd_var": lambda **kw: bocpd_spec("var", **kw),
    "cusum_logsq": lambda **kw: cusum_selfstart_spec(transform=logsq, name="cusum_logsq", **kw),
    "two_window_var": lambda **kw: two_window_spec(w=20, W=60, family="var", **kw),
    "bocpd_corr": lambda **kw: bocpd_spec("corr", window=20, **kw),
    "two_window_corr": lambda **kw: two_window_pair_spec("corr", **kw),
    "bocpd_beta": lambda **kw: bocpd_spec("beta", window=20, **kw),
    "two_window_beta": lambda **kw: two_window_pair_spec("beta", **kw),
}


def make_spec(name: str, kw: dict | None = None):
    kw = dict(kw or {})
    tname = kw.pop("transform", None)
    s = SPECS[name](**kw)
    if name.startswith("two_window") or name == "rolling_z":
        pass
    s.name = name if not tname else s.name
    return _wrap(s, tname) if tname else s


# ---------------------------------------------------------------------------------------------------------------
# generators
# ---------------------------------------------------------------------------------------------------------------

def gen_mean(rng, n, tau=None, delta=0.0, noise="gaussian", **nk):
    e = unit_noise(n, rng, noise, **nk)
    if tau is not None:
        e[tau:] += delta
    return e


def gen_var(rng, n, tau=None, ratio=1.0, noise="gaussian", **nk):
    e = unit_noise(n, rng, noise, **nk)
    if tau is not None:
        e[tau:] *= np.sqrt(ratio)
    return e


def gen_corr(rng, n, tau=None, rho0=0.2, rho1=None):
    rho1 = rho0 if rho1 is None else rho1
    z = rng.standard_normal((n, 2))
    r = np.full(n, rho0) if tau is None else np.where(np.arange(n) < tau, rho0, rho1)
    return np.column_stack([z[:, 0], r * z[:, 0] + np.sqrt(1 - r ** 2) * z[:, 1]])


def gen_beta(rng, n, tau=None, b0=1.0, b1=None):
    b1 = b0 if b1 is None else b1
    x = rng.standard_normal(n)
    b = np.full(n, b0) if tau is None else np.where(np.arange(n) < tau, b0, b1)
    return np.column_stack([b * x + rng.standard_normal(n), x])


GENS = {"mean": gen_mean, "var": gen_var, "corr": gen_corr, "beta": gen_beta}


# ---------------------------------------------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------------------------------------------

def task_null_rm(args):
    name, kw, gname, gkw, n, seed = args
    spec = make_spec(name, kw)
    x = GENS[gname](np.random.default_rng(seed), n, **gkw)
    return running_max(spec.stat(x)).astype(np.float32)


def task_stat(args):
    """Statistic path on a change path (for threshold sweeps)."""
    name, kw, gname, gkw, n, tau, seed = args
    spec = make_spec(name, kw)
    x = GENS[gname](np.random.default_rng(seed), n, tau=tau, **gkw)
    return np.nan_to_num(np.asarray(spec.stat(x), dtype=float), nan=-np.inf).astype(np.float32)


def task_change(args):
    name, kw, h, gname, gkw, n, tau, seed = args
    spec = make_spec(name, kw)
    x = GENS[gname](np.random.default_rng(seed), n, tau=tau, **gkw)
    al = np.asarray(spec.alarms(x, h), dtype=int)
    al = al[al >= spec.start]
    after = al[al >= tau]
    return {"delay": float(after[0] - tau) if after.size else np.nan, "censored": int(after.size == 0),
            "fa_before": int(np.sum(al < tau)), "horizon": n - tau}


def calibrate_detector(name, kw, gname, gkw, arl0, n_paths, seed0, workers=None):
    n = int(5 * arl0 + 120)
    rms = pmap(task_null_rm, [(name, kw, gname, gkw, n, seed0 + i) for i in range(n_paths)], workers)
    spec = make_spec(name, kw)
    return calibrate_spec(spec, list(rms), arl0), spec.start


def null_arl(name, kw, h, gname, gkw, n_paths, seed0, n=2500, workers=None):
    rms = pmap(task_null_rm, [(name, kw, gname, gkw, n, seed0 + i) for i in range(n_paths)], workers)
    start = make_spec(name, kw).start
    t = []
    for rm in rms:
        j = int(np.searchsorted(rm, h, side="left"))
        t.append((j if j < rm.size else rm.size) - start)
    t = np.asarray(t, dtype=float)
    cens = float(np.mean(t >= n - start))
    return {"arl0_mean": float(t.mean()), "arl0_median": float(np.median(t)), "censored_share": cens,
            "arl0_se": float(t.std(ddof=1) / np.sqrt(t.size))}


def delays(name, kw, h, gname, gkw, n, tau, reps, seed0, workers=None):
    res = pmap(task_change, [(name, kw, h, gname, gkw, n, tau, seed0 + i) for i in range(reps)], workers)
    d = np.array([r["delay"] for r in res])
    det = np.isfinite(d)
    out = {"reps": reps, "detected": float(det.mean()), "fa_before_rate": float(np.mean([r["fa_before"] > 0 for r in res]))}
    if det.any():
        dd = d[det]
        boot = np.random.default_rng(0).choice(dd, size=(1000, dd.size)).mean(axis=1)
        out.update({"sadd_mean": float(dd.mean()), "sadd_median": float(np.median(dd)),
                    "sadd_p90": float(np.quantile(dd, 0.9)), "sadd_ci": [float(np.quantile(boot, 0.025)),
                                                                          float(np.quantile(boot, 0.975))]})
    else:
        out.update({"sadd_mean": np.nan, "sadd_median": np.nan, "sadd_p90": np.nan, "sadd_ci": [np.nan, np.nan]})
    # delays of undetected runs are censored at the horizon: report the censored mean as a bound
    out["sadd_mean_censored"] = float(np.where(det, d, n - tau).mean())
    return out


# ---------------------------------------------------------------------------------------------------------------
# E1 + E2: operating characteristics and matched-ARL0 comparison
# ---------------------------------------------------------------------------------------------------------------

E2_DETECTORS = ["bocpd", "cusum_oracle", "shiryaev_roberts", "cusum_selfstart", "glr_selfstart", "page_hinkley",
                "rolling_z", "two_window_mean", "bocpd_w50"]
POST_HOC = {"bocpd_w50", "bocpd_var_w50", "bocpd_corr_w50", "bocpd_beta_w50"}
E2_DELTAS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def run_e1_e2(quick=False, workers=None):
    arl0 = 500.0
    n_cal = 100 if quick else 300
    reps = 60 if quick else 300
    tau, horizon = 250, 400
    n = tau + horizon
    rec2 = ExperimentRecord("E2-matched-arl", "Matched-ARL0 comparison across shift sizes", "synthetic",
                            settings={"arl0": arl0, "tau": tau, "horizon": horizon, "deltas": E2_DELTAS,
                                      "calibration_paths": n_cal, "replications": reps, "noise": "gaussian iid"},
                            seeds={"master": CAL_SEED, "calibration": CAL_SEED, "evaluation": EVAL_SEED})
    cal, rows = {}, []
    for k, name in enumerate(E2_DETECTORS):
        c, start = calibrate_detector(name, {}, "mean", {}, arl0, n_cal, CAL_SEED + 10_000 * k, workers)
        test = null_arl(name, {}, c["threshold"], "mean", {}, n_cal, EVAL_SEED + 10_000 * k, workers=workers)
        cal[name] = {**c, "start": start, "arl0_test_paths": test}
        spec = make_spec(name)
        for j, dl in enumerate(E2_DELTAS):
            r = delays(name, {}, c["threshold"], "mean", {"delta": dl}, n, tau, reps, EVAL_SEED + 500_000 + 1000 * j,
                       workers)
            rows.append({"detector": name, "oracle": spec.oracle, "delta": dl, **{k2: v for k2, v in r.items() if k2 != "sadd_ci"},
                         "sadd_ci_lo": r["sadd_ci"][0], "sadd_ci_hi": r["sadd_ci"][1], "threshold": c["threshold"]})
        print(f"  E2 {name:18s} h={c['threshold']:.4g} ARL0 cal {c['arl0_calibration']:.0f} test {test['arl0_mean']:.0f}", flush=True)
    t = pd.DataFrame(rows)
    t["post_hoc"] = t["detector"].isin(POST_HOC)
    piv = t.pivot(index="detector", columns="delta", values="sadd_mean")
    det_rate = t.pivot(index="detector", columns="delta", values="detected")
    d1 = piv[1.0]
    oracle = ["cusum_oracle", "shiryaev_roberts"]
    non_oracle = [d for d in E2_DETECTORS if d not in oracle and d not in POST_HOC]
    h1 = bool(d1[oracle].max() < d1[non_oracle].min())
    h2 = bool(d1["bocpd"] <= 1.25 * d1["cusum_oracle"])
    base = ["rolling_z", "two_window_mean"]
    h3 = bool(all((piv.loc[b, dl] > piv.loc["bocpd", dl]) for b in base for dl in E2_DELTAS if dl >= 0.5))
    h4 = bool(piv.loc["glr_selfstart", 0.5] < piv.loc["cusum_selfstart", 0.5])
    h2p = bool(d1["bocpd_w50"] <= 1.25 * d1["cusum_oracle"])
    h3p = bool(all((piv.loc[b, dl] > piv.loc["bocpd_w50", dl]) for b in base for dl in E2_DELTAS if dl >= 0.5))
    verdicts = [
        verdict("H1", "At delta = 1 both oracle procedures beat every non-oracle detector (mean SADD)", h1,
                f"oracle max {d1[oracle].max():.2f} vs best non-oracle {d1[non_oracle].min():.2f} ({d1[non_oracle].idxmin()})"),
        verdict("H2", "At delta = 1 BOCPD's mean SADD is within 25% of the oracle CUSUM's", h2,
                f"BOCPD {d1['bocpd']:.2f} vs oracle CUSUM {d1['cusum_oracle']:.2f} (ratio {d1['bocpd'] / d1['cusum_oracle']:.2f})"),
        verdict("H3", "Rolling-window baselines are slower than BOCPD at every delta >= 0.5", h3,
                "; ".join(f"d={dl}: rolling {piv.loc['rolling_z', dl]:.1f}, two-window {piv.loc['two_window_mean', dl]:.1f}, "
                          f"BOCPD {piv.loc['bocpd', dl]:.1f}" for dl in E2_DELTAS if dl >= 0.5)),
        verdict("H4", "At delta = 0.5 the self-starting GLR beats the self-starting CUSUM", h4,
                f"GLR {piv.loc['glr_selfstart', 0.5]:.1f} vs CUSUM {piv.loc['cusum_selfstart', 0.5]:.1f}"),
        verdict("H2-post-hoc", "(post hoc, w = 50) BOCPD's mean SADD at delta = 1 is within 25% of the oracle CUSUM's", h2p,
                f"BOCPD w=50 {d1['bocpd_w50']:.2f} (detected {det_rate.loc['bocpd_w50', 1.0]:.0%}) vs oracle CUSUM "
                f"{d1['cusum_oracle']:.2f}; registered w=10: {d1['bocpd']:.2f} (detected {det_rate.loc['bocpd', 1.0]:.0%})"),
        verdict("H3-post-hoc", "(post hoc, w = 50) rolling-window baselines are slower than BOCPD at every delta >= 0.5", h3p,
                "; ".join(f"d={dl}: BOCPD w=50 {piv.loc['bocpd_w50', dl]:.1f}" for dl in E2_DELTAS if dl >= 0.5)),
    ]
    caltab = pd.DataFrame([{"detector": k, "threshold": v["threshold"], "arl0_calibration": v["arl0_calibration"],
                            "arl0_test_mean": v["arl0_test_paths"]["arl0_mean"],
                            "arl0_test_median": v["arl0_test_paths"]["arl0_median"],
                            "arl0_test_se": v["arl0_test_paths"]["arl0_se"],
                            "censored_share": v["arl0_test_paths"]["censored_share"],
                            "notes": make_spec(k).notes} for k, v in cal.items()])
    rec2.write({"sadd_mean_delta1": d1.to_dict(), "calibration": {k: v["threshold"] for k, v in cal.items()}},
               {"delays": t, "calibration": caltab}, verdicts)
    # ---------------- E1: threshold sweeps for the operating-characteristic curves
    rec1 = ExperimentRecord("E1-operating-curves", "Operating characteristics: delay versus false alarms", "synthetic",
                            settings={"tau": 100, "deltas": [0.5, 1.0, 2.0], "paths": n_cal},
                            seeds={"master": CAL_SEED + 900_000})
    rows = []
    tau1, n1 = 100, 500
    for k, name in enumerate(["bocpd", "cusum_selfstart", "glr_selfstart", "two_window_mean", "page_hinkley", "bocpd_w50"]):
        spec = make_spec(name)
        rms = pmap(task_null_rm, [(name, {}, "mean", {}, 3000, CAL_SEED + 900_000 + 10_000 * k + i) for i in range(n_cal)],
                   workers)
        lo, hi = spec.bounds
        grid = np.unique(np.concatenate([np.quantile(np.concatenate([r[-1:] for r in rms]), np.linspace(0.02, 0.98, 25)),
                                         [cal.get(name, {}).get("threshold", np.nan)]]))
        grid = grid[np.isfinite(grid)]
        for dl in (0.5, 1.0, 2.0):
            stats_ = pmap(task_stat, [(name, {}, "mean", {"delta": dl}, n1, tau1, EVAL_SEED + 900_000 + 10_000 * k + i)
                                      for i in range(n_cal)], workers)
            for h in grid:
                fp = []
                for rm in rms:
                    j = int(np.searchsorted(rm, h, side="left"))
                    fp.append((j if j < rm.size else rm.size) - spec.start)
                arl = float(np.mean(fp))
                dd, fa = [], 0
                for s in stats_:
                    hit = np.nonzero(s >= h)[0]
                    hit = hit[hit >= spec.start]
                    if hit.size and hit[0] < tau1:
                        fa += 1
                        continue
                    if hit.size:
                        dd.append(hit[0] - tau1)
                rows.append({"detector": name, "delta": dl, "threshold": float(h), "arl0": arl,
                             "ced_mean": float(np.mean(dd)) if dd else np.nan,
                             "detected_share": len(dd) / max(len(stats_) - fa, 1),
                             "false_alarm_before_change": fa / len(stats_)})
        print(f"  E1 {name} done", flush=True)
    rec1.write({}, {"curves": pd.DataFrame(rows)}, [], notes="CED = delay conditional on no alarm before the change")
    return {"E1": rec1.exp_id, "E2": rec2.exp_id, "thresholds": {k: v["threshold"] for k, v in cal.items()}}


# ---------------------------------------------------------------------------------------------------------------
# E3 + E4: robustness and sensitivity
# ---------------------------------------------------------------------------------------------------------------

NOISES_E3 = {"gaussian": {}, "t5": {"noise": "t", "df": 5.0}, "t3": {"noise": "t", "df": 3.0},
             "outliers_1pct": {"noise": "gaussian", "outlier_prob": 0.01, "outlier_scale": 6.0}}
NOISES_E4 = {"ar_0.3": {"noise": "gaussian", "phi": 0.3}, "ar_0.6": {"noise": "gaussian", "phi": 0.6},
             "garch": {"noise": "garch"}}


def run_e3_e4(thresholds: dict, quick=False, workers=None):
    arl0 = 500.0
    n_paths = 60 if quick else 200
    reps = 60 if quick else 200
    tau, n = 250, 650
    raw = ["bocpd", "cusum_selfstart", "glr_selfstart", "two_window_mean", "page_hinkley", "bocpd_w50"]
    robust = {"bocpd_huber": ("bocpd", {"transform": "huber"}), "cusum_selfstart_huber": ("cusum_selfstart", {"transform": "huber"}),
              "bocpd_prewhiten": ("bocpd", {"transform": "prewhiten"}),
              "cusum_selfstart_prewhiten": ("cusum_selfstart", {"transform": "prewhiten"})}
    thr = dict(thresholds)
    cal_rows = []
    for k, (label, (name, kw)) in enumerate(robust.items()):
        c, start = calibrate_detector(name, kw, "mean", {}, arl0, n_paths, CAL_SEED + 300_000 + 10_000 * k, workers)
        thr[label] = c["threshold"]
        cal_rows.append({"detector": label, **c, "start": start})
        print(f"  E3/E4 calibrated {label}: h={c['threshold']:.4g}", flush=True)
    rows = []
    all_noises = {**NOISES_E3, **NOISES_E4}
    for i, (nn, nk) in enumerate(all_noises.items()):
        for j, label in enumerate(raw + list(robust)):
            name, kw = robust.get(label, (label, {}))
            if label not in thr or not np.isfinite(thr[label]):
                continue
            na = null_arl(name, kw, thr[label], "mean", nk, n_paths, EVAL_SEED + 1_000_000 + 100_000 * i + 1000 * j,
                          n=2620, workers=workers)
            dl = delays(name, kw, thr[label], "mean", {"delta": 1.0, **nk}, n, tau, reps,
                        EVAL_SEED + 1_500_000 + 100_000 * i + 1000 * j, workers)
            rows.append({"noise": nn, "detector": label, "threshold": thr[label], **na,
                         "arl0_ratio": na["arl0_mean"] / arl0, "sadd_mean_delta1": dl["sadd_mean"],
                         "detected_delta1": dl["detected"], "fa_before_rate_delta1": dl["fa_before_rate"]})
        print(f"  E3/E4 noise {nn} done", flush=True)
    t = pd.DataFrame(rows)
    # prior misspecification for BOCPD (threshold of the calibrated setting)
    pm_rows = []
    for k, (lab, kw) in enumerate([("lambda_25", {"lam": 25.0}), ("lambda_100", {"lam": 100.0}), ("lambda_250", {"lam": 250.0}),
                                   ("lambda_1000", {"lam": 1000.0}), ("lambda_5000", {"lam": 5000.0}),
                                   ("prior_scale_0.25", {"prior_scale": 0.25}), ("prior_scale_4", {"prior_scale": 4.0})]):
        na = null_arl("bocpd", kw, thr["bocpd"], "mean", {}, n_paths, EVAL_SEED + 3_000_000 + 10_000 * k, n=2620,
                      workers=workers)
        dl = delays("bocpd", kw, thr["bocpd"], "mean", {"delta": 1.0}, n, tau, reps, EVAL_SEED + 3_500_000 + 10_000 * k,
                    workers)
        pm_rows.append({"setting": lab, **kw, **na, "sadd_mean_delta1": dl["sadd_mean"], "detected_delta1": dl["detected"]})
    pm = pd.DataFrame(pm_rows)

    def arl(noise, det):
        r = t[(t.noise == noise) & (t.detector == det)]
        return float(r["arl0_mean"].iloc[0]) if len(r) else np.nan

    def sadd(noise, det):
        r = t[(t.noise == noise) & (t.detector == det)]
        return float(r["sadd_mean_delta1"].iloc[0]) if len(r) else np.nan

    h5 = all(arl(nz, d) < 0.5 * arl0 for nz in ("t3", "outliers_1pct") for d in ("bocpd", "cusum_selfstart"))
    h6_arl = all(arl(nz, d) >= 0.5 * arl0 for nz in ("t3", "outliers_1pct") for d in ("bocpd_huber", "cusum_selfstart_huber"))
    h6_cost = all(sadd("gaussian", d + "_huber") <= 1.25 * sadd("gaussian", d) for d in ("bocpd", "cusum_selfstart"))
    h7a = all(arl("ar_0.6", d) < 0.2 * arl0 for d in raw if d not in POST_HOC)
    h7b = all(arl("ar_0.6", d) >= 0.5 * arl0 for d in ("bocpd_prewhiten", "cusum_selfstart_prewhiten"))
    v = [
        verdict("H5", "t(3) noise and 1% outliers cut the ARL0 of BOCPD and the self-starting CUSUM below 50% of nominal",
                h5, "; ".join(f"{d}/{nz}: {arl(nz, d):.0f}" for nz in ("t3", "outliers_1pct") for d in ("bocpd", "cusum_selfstart"))),
        verdict("H6", "Huber clipping keeps ARL0 >= 50% of nominal under t(3) and outliers at <= 25% extra delay",
                h6_arl and h6_cost,
                "; ".join(f"{d}/{nz}: {arl(nz, d):.0f}" for nz in ("t3", "outliers_1pct") for d in ("bocpd_huber", "cusum_selfstart_huber"))
                + "; Gaussian delay " + ", ".join(f"{d}: {sadd('gaussian', d):.1f} vs {sadd('gaussian', d + '_huber'):.1f} clipped"
                                                    for d in ("bocpd", "cusum_selfstart"))),
        verdict("H7", "AR(1) phi=0.6 cuts every i.i.d.-calibrated detector's ARL0 below 20%; prewhitening restores >= 50%",
                h7a and h7b, "; ".join(f"{d}: {arl('ar_0.6', d):.0f}" for d in raw + ["bocpd_prewhiten", "cusum_selfstart_prewhiten"])),
    ]
    rec = ExperimentRecord("E3-E4-robustness", "Heavy tails, outliers, autocorrelation, GARCH and prior misspecification",
                           "synthetic", settings={"arl0_nominal": arl0, "noises": all_noises, "paths": n_paths, "reps": reps,
                                                  "tau": tau, "n": n},
                           seeds={"master": EVAL_SEED + 1_000_000})
    rec.write({"arl0_ratio": {f"{r.noise}.{r.detector}": r.arl0_ratio for r in t.itertuples()}},
              {"robustness": t, "prior_sensitivity": pm, "robust_calibration": pd.DataFrame(cal_rows)}, v)
    return rec.exp_id


# ---------------------------------------------------------------------------------------------------------------
# E5: multiple change points
# ---------------------------------------------------------------------------------------------------------------

def task_e5(args):
    seed, noise_kw, thr = args
    rng = np.random.default_rng(seed)
    x, cps = random_piecewise(1000, rng, mean_len=120, min_len=30, shift_sd=1.5, min_shift=0.75, **noise_kw)
    n = x.size
    out = {}
    for name in ("bocpd", "cusum_selfstart", "glr_selfstart", "two_window_mean", "bocpd_w50"):
        spec = make_spec(name)
        al = np.asarray(spec.alarms(x, thr[name]), dtype=int)
        m = match_online(al, cps[cps >= spec.start], n, max_delay=60)
        out[f"online.{name}"] = {"precision": m["precision"], "recall": m["recall"], "mean_delay": m["mean_delay"],
                                 "fa_per_1000": m["false_alarms_per_1000"],
                                 "f1": (2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"])
                                        if m["n_alarms"] and (m["precision"] + m["recall"]) > 0 else 0.0)}
    s = robust_scale(x)
    cost = NormalMeanCost(sigma2=s * s).fit(x)
    beta = penalty("bic", n, 1)
    segs = {"pelt_bic": pelt(cost, n, beta, min_size=5).changepoints,
            "binseg_bic": binary_segmentation(cost, n, beta=beta, min_size=5).changepoints}
    fh = fearnhead(x, NormalInverseGamma(mu0=float(np.median(x)), kappa0=0.05, alpha0=2.0, beta0=s * s), p_change=1 / 120)
    segs["fearnhead_map"] = fh.map_changepoints
    p = fh.cp_prob.copy()
    p[0] = 0
    peaks = [i for i in range(1, n - 1) if p[i] >= 0.5 and p[i] >= p[i - 1] and p[i] >= p[i + 1]]
    segs["fearnhead_p50"] = np.asarray(peaks, dtype=int)
    for k, est in segs.items():
        mo = match_offline(est, cps, margin=5)
        out[f"offline.{k}"] = {"precision": mo["precision"], "recall": mo["recall"], "f1": mo["f1"],
                               "covering": covering(est, cps, n), "hausdorff": hausdorff(est, cps), "n_est": mo["n_est"]}
    out["n_true"] = int(cps.size)
    return out


def run_e5(thresholds: dict, quick=False, workers=None):
    n_series = 40 if quick else 200
    rows = []
    noises = {"gaussian": {}, "t3": {"noise": "t", "df": 3.0}, "ar_0.5": {"noise": "gaussian", "phi": 0.5}}
    for i, (nn, nk) in enumerate(noises.items()):
        res = pmap(task_e5, [(EVAL_SEED + 4_000_000 + 10_000 * i + s, nk, thresholds) for s in range(n_series)], workers)
        keys = [k for k in res[0] if k != "n_true"]
        for k in keys:
            mode, det = k.split(".", 1)
            vals = pd.DataFrame([r[k] for r in res])
            rows.append({"noise": nn, "mode": mode, "method": det, **vals.mean(numeric_only=True).to_dict(),
                         "f1_se": float(vals["f1"].std(ddof=1) / np.sqrt(len(vals)))})
        print(f"  E5 {nn} done", flush=True)
    t = pd.DataFrame(rows)
    g = t[t.noise == "gaussian"].set_index("method")
    h8 = bool(g.loc["pelt_bic", "f1"] >= 0.8 and g.loc["fearnhead_map", "f1"] >= 0.8 and
              g.loc["binseg_bic", "f1"] >= g.loc["pelt_bic", "f1"] - 0.05)
    h9 = bool(g.loc["bocpd", "f1"] > g.loc["two_window_mean", "f1"])
    h9p = bool(g.loc["bocpd_w50", "f1"] > g.loc["two_window_mean", "f1"])
    v = [verdict("H8", "Gaussian noise: PELT and Fearnhead MAP reach F1 >= 0.80; binary segmentation within 0.05 of PELT", h8,
                 f"PELT {g.loc['pelt_bic', 'f1']:.3f}, Fearnhead {g.loc['fearnhead_map', 'f1']:.3f}, BinSeg {g.loc['binseg_bic', 'f1']:.3f}"),
         verdict("H9", "Online: BOCPD F1 > two-window F1 under Gaussian noise", h9,
                 f"BOCPD {g.loc['bocpd', 'f1']:.3f} vs two-window {g.loc['two_window_mean', 'f1']:.3f}"),
         verdict("H9-post-hoc", "(post hoc, w = 50) online BOCPD F1 > two-window F1 under Gaussian noise", h9p,
                 f"BOCPD w=50 {g.loc['bocpd_w50', 'f1']:.3f} vs two-window {g.loc['two_window_mean', 'f1']:.3f}")]
    t["post_hoc"] = t["method"].isin(POST_HOC)
    rec = ExperimentRecord("E5-multiple-changes", "Multiple change points: precision, recall, F1", "synthetic",
                           settings={"n": 1000, "mean_regime": 120, "min_regime": 30, "shift_sd": 1.5, "min_shift": 0.75,
                                     "series": n_series, "online_max_delay": 60, "offline_margin": 5},
                           seeds={"master": EVAL_SEED + 4_000_000})
    rec.write({"f1": {f"{r.noise}.{r.method}": r.f1 for r in t.itertuples()}}, {"precision_recall": t}, v)
    return rec.exp_id


# ---------------------------------------------------------------------------------------------------------------
# E6 + E7: variance, correlation and relationship changes
# ---------------------------------------------------------------------------------------------------------------

def run_e6_e7(quick=False, workers=None):
    arl0 = 500.0
    n_cal = 80 if quick else 250
    reps = 60 if quick else 250
    cases = [
        ("E6", "var", ["bocpd_var", "cusum_logsq", "two_window_var", "bocpd_var_w50"], "var",
         [{"ratio": r} for r in (0.5, 2.0, 4.0)], 250),
        ("E7", "corr", ["bocpd_corr", "two_window_corr", "bocpd_corr_w50"], "corr",
         [{"rho0": 0.2, "rho1": 0.7}, {"rho0": 0.6, "rho1": 0.0}], 300),
        ("E7", "beta", ["bocpd_beta", "two_window_beta", "bocpd_beta_w50"], "beta",
         [{"b0": 1.0, "b1": 1.5}, {"b0": 1.0, "b1": 0.5}], 250),
    ]
    rows, cal_rows = [], []
    for ci, (eid, fam, dets, gname, settings, tau) in enumerate(cases):
        for k, name in enumerate(dets):
            null_kw = {"rho0": settings[0]["rho0"]} if fam == "corr" else ({"b0": 1.0} if fam == "beta" else {})
            c, start = calibrate_detector(name, {}, gname, null_kw, arl0, n_cal, CAL_SEED + 5_000_000 + 100_000 * ci + 10_000 * k,
                                          workers)
            cal_rows.append({"family": fam, "detector": name, **c, "start": start})
            for j, st in enumerate(settings):
                r = delays(name, {}, c["threshold"], gname, st, tau + 400, tau, reps,
                           EVAL_SEED + 5_000_000 + 100_000 * ci + 10_000 * k + 1000 * j, workers)
                rows.append({"experiment": eid, "family": fam, "detector": name, "setting": str(st), "threshold": c["threshold"],
                             **{kk: vv for kk, vv in r.items() if kk != "sadd_ci"}})
            print(f"  {eid} {fam} {name} h={c['threshold']:.4g}", flush=True)
    t = pd.DataFrame(rows)
    # GARCH null for the variance detectors (volatility clustering without a regime change)
    g_rows = []
    for k, name in enumerate(["bocpd_var", "cusum_logsq", "two_window_var"]):
        h = t[(t.detector == name)]["threshold"].iloc[0]
        na = null_arl(name, {}, h, "var", {"noise": "garch"}, n_cal, EVAL_SEED + 5_900_000 + 10_000 * k, n=2620,
                      workers=workers)
        g_rows.append({"detector": name, **na})
    gt = pd.DataFrame(g_rows)

    def m(det, setting):
        r = t[(t.detector == det) & (t.setting == str(setting))]
        return float(r["sadd_mean"].iloc[0])

    t["post_hoc"] = t["detector"].isin(POST_HOC)
    h10 = all(m("bocpd_var", {"ratio": r}) < m("two_window_var", {"ratio": r}) for r in (0.5, 2.0, 4.0))
    h11 = all(m("bocpd_corr", st) < m("two_window_corr", st) for st in cases[1][4]) and \
        all(m("bocpd_beta", st) < m("two_window_beta", st) for st in cases[2][4])
    h10p = all(m("bocpd_var_w50", {"ratio": r}) < m("two_window_var", {"ratio": r}) for r in (0.5, 2.0, 4.0))
    h11p = all(m("bocpd_corr_w50", st) < m("two_window_corr", st) for st in cases[1][4]) and \
        all(m("bocpd_beta_w50", st) < m("two_window_beta", st) for st in cases[2][4])

    def dr(det, setting):
        r = t[(t.detector == det) & (t.setting == str(setting))]
        return float(r["detected"].iloc[0])

    v6 = [verdict("H10", "BOCPD (variance) beats the two-window variance ratio at every ratio", h10,
                  "; ".join(f"ratio {r}: BOCPD {m('bocpd_var', {'ratio': r}):.1f} (detected {dr('bocpd_var', {'ratio': r}):.0%}) "
                            f"vs two-window {m('two_window_var', {'ratio': r}):.1f}" for r in (0.5, 2.0, 4.0))),
          verdict("H10-post-hoc", "(post hoc, w = 50) BOCPD (variance) beats the two-window variance ratio at every ratio", h10p,
                  "; ".join(f"ratio {r}: BOCPD w=50 {m('bocpd_var_w50', {'ratio': r}):.1f} (detected "
                            f"{dr('bocpd_var_w50', {'ratio': r}):.0%})" for r in (0.5, 2.0, 4.0)))]
    v7 = [verdict("H11", "BOCPD beats the two-window correlation and beta tests in all four cases", h11,
                  "; ".join(f"{st}: BOCPD {m('bocpd_corr' if 'rho0' in st else 'bocpd_beta', st):.1f} vs two-window "
                            f"{m('two_window_corr' if 'rho0' in st else 'two_window_beta', st):.1f}"
                            for st in cases[1][4] + cases[2][4])),
          verdict("H11-post-hoc", "(post hoc, w = 50) BOCPD beats the two-window tests in all four cases", h11p,
                  "; ".join(f"{st}: BOCPD w=50 {m('bocpd_corr_w50' if 'rho0' in st else 'bocpd_beta_w50', st):.1f}"
                            for st in cases[1][4] + cases[2][4]))]
    rec6 = ExperimentRecord("E6-volatility", "Variance (volatility) changes at matched ARL0", "synthetic",
                            settings={"arl0": arl0, "ratios": [0.5, 2, 4], "tau": 250, "reps": reps},
                            seeds={"master": EVAL_SEED + 5_000_000})
    rec6.write({}, {"delays": t[t.family == "var"], "garch_null": gt, "calibration": pd.DataFrame(cal_rows)}, v6)
    rec7 = ExperimentRecord("E7-correlation-beta", "Correlation and relationship breaks at matched ARL0", "synthetic",
                            settings={"arl0": arl0, "corr": cases[1][4], "beta": cases[2][4], "reps": reps},
                            seeds={"master": EVAL_SEED + 5_100_000})
    rec7.write({}, {"delays": t[t.family != "var"]}, v7)
    return [rec6.exp_id, rec7.exp_id]


# ---------------------------------------------------------------------------------------------------------------
# E8: HSMM versus HMM
# ---------------------------------------------------------------------------------------------------------------

def _boundaries(states):
    return np.nonzero(np.diff(states) != 0)[0] + 1


def task_e8(seed):
    from hmmlearn import hmm  # optional dependency (production baseline)
    rng = np.random.default_rng(seed)
    D = 300
    truth = GaussianHSMM(means=[0.0, 1.2], variances=[1.0, 1.0], trans=[[0, 1], [1, 0]], init=[0.5, 0.5],
                         dur_pmf=np.stack([GaussianHSMM.negbin_pmf(60, 20, D)] * 2))
    xtr, _, _ = truth.sample(2000, rng)
    xte, ste, cps_te = truth.sample(2000, rng)
    q = np.quantile(xtr, [0.25, 0.75])
    model = GaussianHSMM(means=q, variances=[np.var(xtr)] * 2, trans=[[0, 1], [1, 0]], init=[0.5, 0.5],
                         dur_pmf=np.stack([GaussianHSMM.negbin_pmf(30, 2, D)] * 2))
    model.fit(xtr, n_iter=60, tol=1e-7, duration="nonparametric")
    ll_hsmm = model.forward_backward(xte).loglik / xte.size
    st_h, _ = model.viterbi(xte)
    best, best_ll = None, -np.inf
    for r in range(3):
        m = hmm.GaussianHMM(n_components=2, covariance_type="diag", n_iter=300, tol=1e-6, random_state=seed % 100000 + r)
        m.fit(xtr[:, None])
        llr = m.score(xtr[:, None])
        if llr > best_ll:
            best, best_ll = m, llr
    ll_hmm = best.score(xte[:, None]) / xte.size
    st_m = best.predict(xte[:, None])

    def acc(est):
        a = np.mean(est == ste)
        return max(a, 1 - a)

    f_h = match_offline(_boundaries(st_h), cps_te, margin=5)["f1"]
    f_m = match_offline(_boundaries(st_m), cps_te, margin=5)["f1"]
    d = np.arange(1, D + 1)
    return {"seed": seed, "ll_hsmm": ll_hsmm, "ll_hmm": ll_hmm, "f1_hsmm": f_h, "f1_hmm": f_m,
            "acc_hsmm": acc(st_h), "acc_hmm": acc(st_m), "n_true_changes": int(cps_te.size),
            "n_hsmm_changes": int(_boundaries(st_h).size), "n_hmm_changes": int(_boundaries(st_m).size),
            "hsmm_mean_duration": float(np.mean(model.dur_pmf @ d)),
            "hmm_mean_duration": float(np.mean(1 / (1 - np.diag(best.transmat_))))}


def run_e8(quick=False, workers=None):
    n = 6 if quick else 20
    res = pmap(task_e8, [EVAL_SEED + 6_000_000 + i for i in range(n)], workers)
    t = pd.DataFrame(res)
    wins = int((t.ll_hsmm > t.ll_hmm).sum())
    h12 = bool(wins >= int(np.ceil(0.75 * n)) and t.f1_hsmm.mean() > t.f1_hmm.mean())
    v = [verdict("H12", "HSMM beats HMM on test log-likelihood in >= 15/20 pairs and on mean boundary F1", h12,
                 f"wins {wins}/{n}; mean F1 HSMM {t.f1_hsmm.mean():.3f} vs HMM {t.f1_hmm.mean():.3f}; mean LL/obs "
                 f"{t.ll_hsmm.mean():.4f} vs {t.ll_hmm.mean():.4f}; true mean duration 60, HSMM {t.hsmm_mean_duration.mean():.1f}, "
                 f"HMM implied {t.hmm_mean_duration.mean():.1f}")]
    rec = ExperimentRecord("E8-hsmm-vs-hmm", "Hidden semi-Markov versus hidden Markov regimes", "synthetic",
                           settings={"T": 2000, "duration": "negative binomial mean 60 dispersion 20", "means": [0, 1.2],
                                     "pairs": n, "D": 300}, seeds={"master": EVAL_SEED + 6_000_000})
    rec.write({"hsmm_wins": wins, "f1_hsmm": t.f1_hsmm.mean(), "f1_hmm": t.f1_hmm.mean()}, {"pairs": t}, v)
    return rec.exp_id
