"""Calibrate the monitor's alarm thresholds on simulated no-change data.

For each frequency in config/metrics.yaml and each model used at that frequency, simulate null paths (no change),
run the monitor's BOCPD exactly as monitor_series does (prior fitted on the burn-in window of each path), and pick
the threshold on P(r_t < w | data) whose average run length to the first false alarm equals the target ARL0.
The self-starting CUSUM threshold h comes from the exact Brook-Evans ARL (its scores are exactly N(0,1) under
no change).

    python scripts/calibrate_monitor.py [--paths 300] [--seed 20261127]

Writes results/calibration/monitor_thresholds.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ftm import MODEL_VERSION  # noqa: E402
from ftm.calibration import arl_from_paths, calibrate  # noqa: E402
from ftm.data.provenance import utc_now  # noqa: E402
from ftm.detectors import ConstantHazard, bocpd, h_for_arl0  # noqa: E402
from ftm.monitor import load_metric_config, prepare_model  # noqa: E402

NULLS = {
    "mean": lambda rng, n: rng.standard_normal(n),
    "ar1": lambda rng, n: _ar1(rng, n, 0.6),
    "corr": lambda rng, n: rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 1]], size=n),
    "beta": lambda rng, n: _beta(rng, n),
}


def _ar1(rng, n, phi):
    e = rng.standard_normal(n + 50)
    x = np.zeros(n + 50)
    for t in range(1, n + 50):
        x[t] = phi * x[t - 1] + e[t] * np.sqrt(1 - phi * phi)
    return x[50:]


def _beta(rng, n):
    x = rng.standard_normal(n)
    return np.column_stack([0.8 * x + 0.6 * rng.standard_normal(n), x])


def stat_path(model, path, fc, lam):
    obs, cm, _ = prepare_model(model, path, int(fc["burn_in"]))
    offset = len(path) - len(obs)
    r = bocpd(obs, cm, ConstantHazard(lam), window=int(fc["window"]), threshold=None, track_params=False,
              store_max=2)
    s = np.r_[np.full(offset, np.nan), r.recent_prob]
    s[: int(fc["burn_in"])] = np.nan
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261127)
    a = ap.parse_args()
    cfg = load_metric_config()
    models_by_freq = {}
    for m in cfg["metrics"].values():
        models_by_freq.setdefault(m["freq"], set()).add(m["model"])
    out = {"schema": "ftm.calibration/1", "model_version": MODEL_VERSION, "generated_at": utc_now(),
           "seed": a.seed, "paths": a.paths, "data_class": "synthetic", "thresholds": {}, "details": {}}
    rng = np.random.default_rng(a.seed)
    for freq, fc in cfg["frequencies"].items():
        arl0 = float(fc["arl0"])
        burn = int(fc["burn_in"])
        n = int(6 * arl0 + burn)
        lam = float(fc["expected_regime"])
        out["thresholds"][freq] = {"cusum_h": h_for_arl0(0.5, arl0)}
        for model in sorted(models_by_freq.get(freq, [])):
            t0 = time.time()
            paths = []
            for _ in range(a.paths):
                s = stat_path(model, NULLS[model](rng, n), fc, lam)
                s = np.nan_to_num(s, nan=-np.inf)
                paths.append(np.maximum.accumulate(s))
            target = arl0 + burn                         # first-passage index counts the burn-in
            lo, hi = 0.01, 0.999999
            try:
                thr = calibrate(paths, target, lo, hi)
                achieved = arl_from_paths(paths, thr) - burn
                note = ""
            except ValueError as e:
                thr = hi
                achieved = arl_from_paths(paths, hi) - burn
                note = f"target not reachable: {e}"
            out["thresholds"][freq][model] = float(thr)
            out["details"][f"{freq}.{model}"] = {"arl0_target": arl0, "arl0_achieved_on_calibration_paths": achieved,
                                                 "path_length": n, "burn_in": burn, "window": int(fc["window"]),
                                                 "expected_regime": lam, "note": note,
                                                 "seconds": round(time.time() - t0, 1)}
            print(f"{freq:9s} {model:5s} threshold {thr:.4f}  ARL0 {achieved:7.1f} (target {arl0:.0f}) {note}", flush=True)
    dest = ROOT / "results" / "calibration"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "monitor_thresholds.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", dest / "monitor_thresholds.json")


if __name__ == "__main__":
    main()
