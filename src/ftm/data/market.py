"""Daily market data and the derived series the monitors use.

Source: Yahoo Finance chart API (adjusted closes, volume). These are third-party data: they stay in the local cache
(data/ is git-ignored) and only derived statistics are exported - weekly realised volatility, abnormal log volume,
rolling correlations and betas, and detector outputs. Prices themselves are never written to results/ or the demo.

Derived series
--------------
r_t                 daily log return of the adjusted close
realised vol (week) sqrt(52 * sum of squared daily log returns in the week), annualised, in percent
log RV              log of weekly realised variance: much closer to Gaussian than RV itself, so mean-shift
                    detectors apply (a regime change in volatility = a level shift in log RV)
abnormal volume     log(weekly dollar volume) minus its trailing 52-week median (past data only)
weekly returns      for correlation/beta change detection against a benchmark
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .http import Fetcher, provenance_from_meta

CHART_URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}&interval=1d"
             "&events=div%7Csplit&includeAdjustedClose=true")


def fetch_daily(f: Fetcher, symbol: str, start: str = "1990-01-01", end: str | None = None,
                max_age_hours: float | None = 20.0):
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(pd.Timestamp(end).timestamp()) if end else int(time.time()) + 86400
    data, meta = f.get(CHART_URL.format(sym=symbol, p1=p1, p2=p2), f"yahoo/{symbol}.json", max_age_hours=max_age_hours)
    j = json.loads(data)
    res = j["chart"]["result"][0]
    ts = pd.to_datetime(np.asarray(res["timestamp"], dtype="int64"), unit="s", utc=True)
    tz = res.get("meta", {}).get("exchangeTimezoneName", "America/New_York")
    dates = ts.tz_convert(tz).normalize().tz_localize(None)
    q = res["indicators"]["quote"][0]
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
    df = pd.DataFrame({"date": dates, "open": q.get("open"), "high": q.get("high"), "low": q.get("low"),
                       "close": q.get("close"), "volume": q.get("volume")})
    df["adjclose"] = adj if adj is not None else df["close"]
    df["adjclose"] = df["adjclose"].fillna(df["close"])     # the latest session can lack an adjusted close
    df = df.dropna(subset=["close"]).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    prov = provenance_from_meta(f"yahoo.daily.{symbol}", "Yahoo Finance chart API", "vendor-derived-only", meta,
                                time_semantics="exchange trading date; close known after the session",
                                notes="split/dividend-adjusted close used for returns; raw data not redistributed")
    return df, prov


def daily_returns(df: pd.DataFrame) -> pd.Series:
    s = df.set_index("date")["adjclose"].astype(float)
    r = np.log(s).diff().dropna()
    return r[np.isfinite(r)]


def weekly_realised_vol(r: pd.Series, min_days: int = 3) -> pd.DataFrame:
    """Weekly (Friday) realised variance from daily log returns; annualised vol in percent and log variance."""
    g = r.groupby(r.index.to_period("W-FRI"))
    rv = g.apply(lambda x: float(np.sum(x ** 2)) * (5.0 / max(len(x), 1)))   # scale partial weeks to 5 days
    n = g.size()
    out = pd.DataFrame({"week": rv.index.to_timestamp(how="end").normalize(), "rv": rv.values, "n": n.values})
    out = out[out["n"] >= min_days]
    out["vol_ann_pct"] = 100.0 * np.sqrt(52.0 * out["rv"])
    out["log_rv"] = np.log(np.maximum(out["rv"], 1e-12))
    return out.reset_index(drop=True)


def weekly_returns(df: pd.DataFrame) -> pd.Series:
    s = df.set_index("date")["adjclose"].astype(float)
    w = s.resample("W-FRI").last().dropna()
    return np.log(w).diff().dropna()


def abnormal_volume(df: pd.DataFrame, lookback_weeks: int = 52) -> pd.DataFrame:
    d = df.set_index("date")
    dv = (d["close"] * d["volume"]).resample("W-FRI").sum()
    dv = dv[dv > 0]
    lv = np.log(dv)
    base = lv.shift(1).rolling(lookback_weeks, min_periods=lookback_weeks // 2).median()
    out = pd.DataFrame({"week": lv.index, "log_dollar_volume": lv.values, "abnormal": (lv - base).values})
    return out.dropna().reset_index(drop=True)


def rolling_corr_beta(a: pd.Series, b: pd.Series, window: int = 26) -> pd.DataFrame:
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    c = j["a"].rolling(window).corr(j["b"])
    beta = j["a"].rolling(window).cov(j["b"]) / j["b"].rolling(window).var()
    return pd.DataFrame({"date": j.index, "corr": c.values, "beta": beta.values}).dropna().reset_index(drop=True)
