"""Shared machinery: detector specs, calibration at a common false-alarm rate, parallel replication, result files."""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .. import MODEL_VERSION, __version__
from ..calibration import arl_from_paths, calibrate
from ..data.provenance import sha256_file, utc_now
from ..detectors import (BayesianLinearRegression, ConstantHazard, NormalInverseGamma, ZeroMeanInverseWishart,
                         ZeroMeanNormalIG, bocpd, cusum, glr_mean_online, page_hinkley, rolling_beta, rolling_zscore,
                         self_starting_cusum, self_starting_transform, shiryaev_roberts, two_window_correlation,
                         two_window_mean, two_window_variance)
from ..detectors.base import alarms_from_statistic
from ..detectors.sequential import gaussian_llr

ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------------------------------------------
# detector specs
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class Spec:
    """An online detector: ``stat(x)`` is its monitoring statistic without restarts (first passage = first alarm),
    ``alarms(x, h)`` its alarm sequence with its own restart rule. ``start`` = first index allowed to alarm."""

    name: str
    stat: Callable
    alarms: Callable
    start: int
    bounds: tuple
    family: str = "mean"
    notes: str = ""
    oracle: bool = False


INF = 1e300


def _bocpd_model(kind, x, burn, prior_scale=1.0):
    tr = np.asarray(x)[:burn]
    if kind == "mean":
        s = float(np.std(tr, ddof=1)) * prior_scale
        return NormalInverseGamma(mu0=float(np.mean(tr)), kappa0=0.05, alpha0=2.0, beta0=s * s)
    if kind == "var":
        m = ZeroMeanNormalIG.from_data(tr, alpha0=2.0)
        m.beta0 *= prior_scale ** 2
        return m
    if kind == "corr":
        return ZeroMeanInverseWishart.from_data(tr, nu0=5.0)
    if kind == "beta":
        y, z = tr[:, 0], tr[:, 1]
        b = float(np.polyfit(z, y, 1)[0])
        resid = y - b * z
        return BayesianLinearRegression(m0=[0.0, b], V0=np.diag([0.5, 1.0]), alpha0=2.0, beta0=float(np.var(resid)))
    raise ValueError(kind)


def _bocpd_obs(kind, x):
    x = np.asarray(x, dtype=float)
    if kind == "beta":
        return np.column_stack([x[:, 0], np.ones(len(x)), x[:, 1]])
    return x


def bocpd_spec(kind="mean", lam=250.0, window=10, burn=50, max_runs=400, prior_scale=1.0) -> Spec:
    def run(x, h):
        m = _bocpd_model(kind, x, burn, prior_scale)
        return bocpd(_bocpd_obs(kind, x), m, ConstantHazard(lam), window=window, threshold=h, burn_in=burn,
                     refractory=window, store_max=2, track_params=False, prune_threshold=1e-10, max_runs=max_runs)

    def stat(x):
        s = run(x, None).recent_prob.copy()
        s[:burn] = np.nan
        return s

    return Spec(f"bocpd", stat, lambda x, h: run(x, h).alarms, burn, (0.05, 0.999999), kind,
                notes=f"BOCPD {kind}, hazard 1/{lam:g}, alarm on P(r<{window}), prior fitted on first {burn} obs")


def cusum_oracle_spec(k=0.5, burn=50) -> Spec:
    """Known pre-change N(0,1); reference value k = delta_design / 2."""
    def stat(x):
        r = cusum(np.asarray(x), k=k, h=INF, restart=False)
        s = r.statistic.copy()
        s[:burn] = np.nan
        return s
    return Spec("cusum_oracle", stat, lambda x, h: cusum(np.asarray(x), k=k, h=h, start=burn).alarms, burn, (0.5, 30.0),
                notes=f"tabular CUSUM, known pre-change mean and sd, k={k}", oracle=True)


def cusum_selfstart_spec(k=0.5, burn=50, transform=None, name="cusum_selfstart") -> Spec:
    def prep(x):
        return transform(np.asarray(x)) if transform else np.asarray(x)

    def stat(x):
        s = self_starting_cusum(prep(x), k=k, h=INF, min_obs=burn).statistic.copy()
        s[:burn] = np.nan
        return s
    return Spec(name, stat, lambda x, h: self_starting_cusum(prep(x), k=k, h=h, min_obs=burn).alarms, burn, (0.5, 40.0),
                notes=f"Hawkins self-starting CUSUM, k={k}, baseline from first {burn} obs, re-baselined after alarms")


def page_hinkley_spec(delta=0.25, burn=50) -> Spec:
    def stat(x):
        s = page_hinkley(np.asarray(x), delta=delta, threshold=INF, alpha=1.0, min_instances=burn).statistic.copy()
        s[:burn] = np.nan
        return s
    return Spec("page_hinkley", stat, lambda x, h: page_hinkley(np.asarray(x), delta=delta, threshold=h, alpha=1.0,
                                                                 min_instances=burn).alarms, burn, (0.5, 200.0),
                notes=f"Page-Hinkley, tolerance delta={delta}, running mean, min_instances={burn}")


def glr_spec(window=200, burn=50, selfstart=True) -> Spec:
    def prep(x):
        if selfstart:
            return np.nan_to_num(self_starting_transform(np.asarray(x), min_obs=burn))
        return np.asarray(x)

    def stat(x):
        s = glr_mean_online(prep(x), window=window, threshold=INF).statistic.copy()
        s[:burn] = np.nan
        return s

    def alarms(x, h):
        a = glr_mean_online(prep(x), window=window, threshold=h).alarms
        return a[a >= burn]
    return Spec("glr_selfstart" if selfstart else "glr_oracle", stat, alarms, burn, (0.5, 60.0), oracle=not selfstart,
                notes=f"window-limited GLR (unknown shift size), window {window}" + (", on self-starting scores" if selfstart else ", known pre-change"))


def shiryaev_roberts_spec(delta=1.0, burn=50) -> Spec:
    def llr(x):
        return gaussian_llr(np.asarray(x), 0.0, delta, 1.0)

    def stat(x):
        s = shiryaev_roberts(llr(x), threshold=INF, restart=False).statistic.copy()
        s[:burn] = np.nan
        return s

    def alarms(x, h):
        a = shiryaev_roberts(llr(x), threshold=float(np.exp(h)), restart=True).alarms
        return a[a >= burn]
    return Spec("shiryaev_roberts", stat, alarms, burn, (0.5, 40.0), oracle=True,
                notes=f"Shiryaev-Roberts, known pre/post means (design shift {delta}); threshold on log R")


def rolling_z_spec(window=50, burn=50) -> Spec:
    def stat(x):
        s = np.abs(rolling_zscore(np.asarray(x), window=window, threshold=INF).statistic)
        s[:burn] = np.nan
        return s
    return Spec("rolling_z", stat, lambda x, h: alarms_from_statistic(stat(x), h, window), burn, (1.0, 12.0),
                notes=f"|x_t - mean| / sd over the previous {window} obs")


def two_window_spec(w=10, W=50, burn=None, family="mean") -> Spec:
    burn = burn if burn is not None else w + W
    f = {"mean": two_window_mean, "var": two_window_variance}[family]

    def stat(x):
        s = np.abs(f(np.asarray(x), w=w, W=W, threshold=INF).statistic)
        s[:burn] = np.nan
        return s
    return Spec(f"two_window_{family}", stat, lambda x, h: alarms_from_statistic(stat(x), h, w), burn, (0.5, 20.0),
                family, notes=f"two-window test, last {w} vs previous {W} obs")


def two_window_pair_spec(kind="corr", w=30, W=90) -> Spec:
    burn = w + W

    def stat(x):
        x = np.asarray(x)
        f = two_window_correlation(x[:, 0], x[:, 1], w=w, W=W, threshold=INF) if kind == "corr" else \
            rolling_beta(x[:, 0], x[:, 1], w=w, W=W, threshold=INF)
        s = np.abs(f.statistic)
        s[:burn] = np.nan
        return s
    return Spec(f"two_window_{kind}", stat, lambda x, h: alarms_from_statistic(stat(x), h, w), burn, (0.5, 20.0), kind,
                notes=f"two-window {'Fisher-z correlation' if kind == 'corr' else 'OLS beta'} difference, last {w} vs previous {W}")


def logsq(x):
    return np.log(np.asarray(x, dtype=float) ** 2 + 1e-12)


# ---------------------------------------------------------------------------------------------------------------
# parallel helpers
# ---------------------------------------------------------------------------------------------------------------

_POOL = None
_POOL_WORKERS = None


def _get_pool(workers: int):
    """One persistent process pool per run: spawning workers on Windows costs seconds (imports), so reuse them.

    BLAS thread limits are set in the parent before the pool starts, so the children inherit them before numpy loads.
    """
    global _POOL, _POOL_WORKERS
    if _POOL is None or _POOL_WORKERS != workers:
        if _POOL is not None:
            _POOL.shutdown(wait=True)
        for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[v] = "1"
        _POOL = ProcessPoolExecutor(max_workers=workers)
        _POOL_WORKERS = workers
        atexit.register(_POOL.shutdown)
    return _POOL


def pmap(fn, items, workers: int | None = None):
    workers = workers or int(os.environ.get("FTM_WORKERS", "4"))
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    pool = _get_pool(workers)
    return list(pool.map(fn, items, chunksize=max(1, len(items) // (workers * 8))))


# ---------------------------------------------------------------------------------------------------------------
# calibration at a common ARL0
# ---------------------------------------------------------------------------------------------------------------

def running_max(stat):
    s = np.nan_to_num(np.asarray(stat, dtype=float), nan=-np.inf)
    return np.maximum.accumulate(s)


def calibrate_spec(spec: Spec, null_paths_rm: list[np.ndarray], arl0: float) -> dict:
    target = arl0 + spec.start
    lo, hi = spec.bounds
    try:
        h = calibrate(null_paths_rm, target, lo, hi)
        note = ""
    except ValueError as e:
        h, note = float("nan"), str(e)
    ach = arl_from_paths(null_paths_rm, h) - spec.start if np.isfinite(h) else float("nan")
    return {"threshold": h, "arl0_calibration": ach, "note": note}


def first_passage_times(rms: list[np.ndarray], h: float, start: int) -> np.ndarray:
    out = []
    for rm in rms:
        j = int(np.searchsorted(rm, h, side="left"))
        out.append((j if j < rm.size else rm.size) - start)
    return np.asarray(out, dtype=float)


# ---------------------------------------------------------------------------------------------------------------
# result files
# ---------------------------------------------------------------------------------------------------------------

def git_state() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True, text=True,
                                    timeout=10).stdout.strip())
        return {"commit": commit or None, "dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"commit": None, "dirty": None}


def source_hash() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "src" / "ftm").rglob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


@dataclass
class ExperimentRecord:
    exp_id: str
    title: str
    data_class: str                         # synthetic | historical | backtest
    hypotheses: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    seeds: dict = field(default_factory=dict)
    started_at: str = field(default_factory=utc_now)
    data: list = field(default_factory=list)

    def out_dir(self) -> Path:
        d = ROOT / "results" / "experiments" / self.exp_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def write(self, metrics: dict, tables: dict[str, pd.DataFrame], verdicts: list[dict], notes: str = "",
              figures: dict | None = None) -> Path:
        d = self.out_dir()
        files = {}
        for name, df in tables.items():
            p = d / f"{name}.csv"
            df.to_csv(p, index=False, lineterminator="\n", float_format="%.6g")
            files[name] = {"path": p.name, "sha256": sha256_file(p), "rows": int(len(df))}
        rec = {"schema": "ftm.experiment/1", "experiment_id": self.exp_id, "title": self.title,
               "data_class": self.data_class, "model_version": MODEL_VERSION, "package_version": __version__,
               "started_at": self.started_at, "finished_at": utc_now(), "code": {**git_state(), "source_sha256": source_hash()},
               "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
                               "pandas": pd.__version__},
               "seeds": self.seeds, "settings": self.settings, "data": self.data, "hypotheses": self.hypotheses,
               "verdicts": verdicts, "metrics": metrics, "tables": files, "notes": notes, "figures": figures or {}}
        (d / "result.json").write_text(json.dumps(_jsonable(rec), indent=1, allow_nan=False), encoding="utf-8")
        self._qros_manifest(d, metrics, files)
        return d

    def _qros_manifest(self, d: Path, metrics: dict, files: dict):
        flat = {k: float(v) for k, v in _flatten(metrics).items() if isinstance(v, (int, float)) and np.isfinite(v)}
        m = {"schema": "qros.run-manifest/1", "project": "financial-time-machine",
             "experiment": {"name": self.title, "family": self.exp_id.split("-")[0] + "-" + self.data_class,
                            "model": "ftm", "model_version": MODEL_VERSION, "tags": [self.data_class],
                            "hypothesis": None},
             "code": {"repo": "RasmusCodes/financial-time-machine", "language": "python", **{k: v for k, v in git_state().items()},
                      "source_sha256": source_hash(), "command": ["python", "scripts/run_experiments.py", "--exp", self.exp_id]},
             "params": _jsonable(self.settings), "seed": int(self.seeds.get("master", 0)) if self.seeds else None,
             "data": [{"role": "table", "dataset": f"{self.exp_id}.{k}", "path": v["path"], "sha256": v["sha256"]}
                      for k, v in files.items()],
             "results": {"metrics": flat},
             "started_at": self.started_at, "finished_at": utc_now()}
        (d / "qros-run.json").write_text(json.dumps(_jsonable(m), indent=1, allow_nan=False), encoding="utf-8")


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if np.isfinite(f) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.strftime("%Y-%m-%d")
    return v


def verdict(hid: str, statement: str, passed: bool | None, evidence: str) -> dict:
    return {"id": hid, "statement": statement, "result": "supported" if passed else ("not supported" if passed is not None else "inconclusive"),
            "evidence": evidence}


def timer():
    t0 = time.time()
    return lambda: round(time.time() - t0, 1)
