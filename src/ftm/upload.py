"""Run the monitor on user-supplied series (CSV upload or a Python list)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core.numerics import robust_scale
from .data.csv_io import first_reported, read_series_csv
from .monitor import SeriesInput, load_metric_config, load_thresholds, monitor_series

FREQS = ("quarterly", "annual", "monthly", "weekly")


def custom_config(name: str, freq: str, model: str = "mean", materiality: float = 1.0, unit: str = "",
                  bad_direction: str | None = None, label: str | None = None) -> dict:
    base = load_metric_config()
    if freq not in base["frequencies"]:
        raise ValueError(f"freq must be one of {sorted(base['frequencies'])}")
    return {"metrics": {name: {"label": label or name, "unit": unit, "family": "upload", "freq": freq, "model": model,
                               "materiality": float(materiality), "bad_direction": bad_direction, "alert": "upload_shift"}},
            "frequencies": base["frequencies"]}


def monitor_values(values, dates=None, known_at=None, *, name: str = "upload", entity: str = "upload",
                   freq: str = "quarterly", model: str = "mean", materiality: float | None = None, unit: str = "",
                   bad_direction: str | None = None, thresholds_path=None, replay: bool = False) -> dict:
    v = np.asarray(values, dtype=float)
    n = v.shape[0]
    if dates is None:
        start = pd.Timestamp("2000-01-01")
        step = {"quarterly": "QE", "annual": "YE", "monthly": "ME", "weekly": "W-FRI"}[freq]
        dates = pd.date_range(start, periods=n, freq=step)
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    known = pd.DatetimeIndex(pd.to_datetime(known_at)) if known_at is not None else dates
    if materiality is None:
        s = robust_scale(v if v.ndim == 1 else v[:, 0])
        materiality = 2.0 * s if np.isfinite(s) and s > 0 else 1.0
        note = "materiality not given: set to 2 robust noise sd (a statistical, not economic, threshold)"
    else:
        note = ""
    cfg = custom_config(name, freq, model, materiality, unit, bad_direction)
    s = SeriesInput(entity, name, dates, v, known, data_class="user-upload", licence="user-upload", source="upload")
    res = monitor_series(s, load_thresholds(thresholds_path), cfg, replay=replay)
    if note:
        res["note"] = note
    return res


def monitor_csv(src, *, freq: str = "quarterly", model: str = "mean", materiality: float | None = None,
                thresholds_path=None) -> dict:
    long, warns = read_series_csv(src)
    fr = first_reported(long)
    out = {"warnings": warns, "series": []}
    for (ent, ser), g in fr.groupby(["entity", "series"]):
        g = g.sort_values("date")
        out["series"].append(monitor_values(g["value"].to_numpy(), g["date"], g["known_at"], name=str(ser),
                                            entity=str(ent), freq=freq, model=model, materiality=materiality,
                                            thresholds_path=thresholds_path))
    return out
