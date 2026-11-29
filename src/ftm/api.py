"""REST API (FastAPI). Optional: `pip install financial-time-machine[api]`, then `ftm serve`.

Endpoints (all JSON; schemas in schemas/ and docs/API.md)
  GET  /health                         liveness and versions
  GET  /meta                           project metadata (project.json)
  GET  /series                         index of monitored series (results/monitor/index.json)
  GET  /series/{entity}/{metric}       one monitor result (ftm.monitor-series/1)
  GET  /alerts                         alerts, filter with ?entity=&metric=&label=
  GET  /experiments                    experiment summaries and verdicts
  POST /detect                         run detectors on posted values
  POST /upload                         run the monitor on an uploaded CSV

(No `from __future__ import annotations` here: FastAPI must see the request models as real classes.)
"""
import json
from pathlib import Path

import numpy as np

from . import MODEL_VERSION, __version__
from .detectors import (ConstantHazard, NormalInverseGamma, NormalMeanVarCost, ZeroMeanNormalIG, bocpd, cusum,
                        page_hinkley, pelt, penalty, self_starting_cusum)
from .upload import monitor_csv, monitor_values

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def detect(values, detector: str = "bocpd", params: dict | None = None) -> dict:
    """Run one detector on a list of numbers. Returns its statistic path and alarms."""
    x = np.asarray(values, dtype=float)
    p = dict(params or {})
    if detector == "bocpd":
        burn = int(p.get("burn_in", max(5, min(20, x.size // 5))))
        if p.get("model", "mean") == "variance":
            m = ZeroMeanNormalIG.from_data(x[:burn], alpha0=2.0)
        else:
            s = float(np.std(x[:burn], ddof=1)) or 1.0
            m = NormalInverseGamma(float(np.mean(x[:burn])), 0.05, 2.0, s * s)
        r = bocpd(x, m, ConstantHazard(float(p.get("expected_regime", 50))), window=int(p.get("window", 5)),
                  threshold=float(p.get("threshold", 0.5)), burn_in=burn, store_max=min(x.size, 200))
        return {"detector": "bocpd", "recent_prob": r.recent_prob.tolist(), "cp_prob": r.cp_prob.tolist(),
                "map_run_length": r.map_rl.tolist(), "alarms": r.alarms.tolist(), "locations": r.locations.tolist(),
                "log_evidence": r.log_evidence}
    if detector == "cusum":
        mu, sd = float(p.get("mean", np.mean(x[:20]))), float(p.get("sd", np.std(x[:20], ddof=1) or 1.0))
        r = cusum((x - mu) / sd, k=float(p.get("k", 0.5)), h=float(p.get("h", 5.0)))
        return {"detector": "cusum", "statistic": r.statistic.tolist(), "alarms": r.alarms.tolist(),
                "locations": r.locations.tolist()}
    if detector == "self_starting_cusum":
        r = self_starting_cusum(x, k=float(p.get("k", 0.5)), h=float(p.get("h", 5.0)), min_obs=int(p.get("min_obs", 4)))
        return {"detector": detector, "statistic": [None if not np.isfinite(v) else v for v in r.statistic],
                "alarms": r.alarms.tolist(), "locations": r.locations.tolist()}
    if detector == "page_hinkley":
        r = page_hinkley(x, delta=float(p.get("delta", 0.005)), threshold=float(p.get("threshold", 50.0)),
                         alpha=float(p.get("alpha", 1.0)), min_instances=int(p.get("min_instances", 30)))
        return {"detector": detector, "statistic": r.statistic.tolist(), "alarms": r.alarms.tolist()}
    if detector == "pelt":
        beta = float(p.get("penalty", penalty("bic", x.size, 2)))
        r = pelt(NormalMeanVarCost(add=1e-12).fit(x), x.size, beta, min_size=int(p.get("min_size", 2)))
        return {"detector": "pelt", "changepoints": r.changepoints.tolist(), "penalty": beta}
    raise ValueError(f"unknown detector {detector}")


def create_app():
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from pydantic import BaseModel

    app = FastAPI(title="Financial Time Machine", version=__version__,
                  description="Structural-change detection for financial time series")

    class DetectRequest(BaseModel):
        values: list[float]
        detector: str = "bocpd"
        params: dict = {}

    class MonitorRequest(BaseModel):
        values: list[float]
        dates: list[str] | None = None
        known_at: list[str] | None = None
        freq: str = "quarterly"
        model: str = "mean"
        materiality: float | None = None
        name: str = "upload"

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "model_version": MODEL_VERSION,
                "monitor_results": (RESULTS / "monitor" / "index.json").exists()}

    @app.get("/meta")
    def meta():
        return _read(ROOT / "project.json")

    @app.get("/series")
    def series():
        p = RESULTS / "monitor" / "index.json"
        if not p.exists():
            raise HTTPException(404, "run scripts/run_monitors.py first")
        return _read(p)

    @app.get("/series/{entity}/{metric}")
    def one(entity: str, metric: str):
        p = RESULTS / "monitor" / "series" / f"{entity.replace(':', '_')}__{metric}.json"
        if not p.exists():
            raise HTTPException(404, "unknown series")
        return _read(p)

    @app.get("/alerts")
    def alerts(entity: str | None = None, metric: str | None = None, label: str | None = None):
        p = RESULTS / "monitor" / "alerts.json"
        if not p.exists():
            raise HTTPException(404, "run scripts/run_monitors.py first")
        rows = _read(p)
        return [r for r in rows if (entity is None or r["entity"] == entity) and (metric is None or r["metric"] == metric)
                and (label is None or r["label"] == label)]

    @app.get("/experiments")
    def experiments():
        out = []
        d = RESULTS / "experiments"
        for rj in sorted(d.glob("*/result.json")) if d.exists() else []:
            r = _read(rj)
            out.append({k: r.get(k) for k in ("experiment_id", "title", "data_class", "finished_at", "verdicts", "metrics")})
        return out

    @app.post("/detect")
    def post_detect(req: DetectRequest):
        try:
            return detect(req.values, req.detector, req.params)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/monitor")
    def post_monitor(req: MonitorRequest):
        try:
            return monitor_values(req.values, req.dates, req.known_at, name=req.name, freq=req.freq, model=req.model,
                                  materiality=req.materiality,
                                  thresholds_path=RESULTS / "calibration" / "monitor_thresholds.json")
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/upload")
    async def upload(file: UploadFile = File(...), freq: str = "quarterly", model: str = "mean",
                     materiality: float | None = None):
        data = await file.read()
        try:
            return monitor_csv(data, freq=freq, model=model, materiality=materiality,
                               thresholds_path=RESULTS / "calibration" / "monitor_thresholds.json")
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    return app
