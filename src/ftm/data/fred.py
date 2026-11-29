"""Macro and credit series: FRED (Census M3 orders/shipments, BLS producer prices, Moody's spreads), the Federal
Reserve's Gilchrist-Zakrajsek credit spread, and U.S. Treasury yields.

Timing: FRED serves the *latest vintage*, i.e. revised data. A value for month m was not public at the end of
month m (Census M3 advance figures come about 4 weeks later, full M3 about 5 weeks; PPI about 2 weeks). For
point-in-time use, ``known_at`` is set to period end + ``publication_lag_days`` (a conservative lag), and the
revisions themselves are a documented limitation (see docs/DATA.md); ALFRED vintages would remove it.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from .http import Fetcher, provenance_from_meta

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
FRED_PAGE = "https://fred.stlouisfed.org/series/{sid}"
GZ_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"
TREASURY_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
                "{year}/all?type=daily_treasury_yield_curve&_format=csv")

# Licence of each FRED series by original publisher: Census/BLS/BEA are public domain; Moody's is third-party.
VENDOR_SERIES = {"BAA10Y", "AAA10Y", "BAA", "AAA"}


def fetch_fred(f: Fetcher, sid: str, max_age_hours: float | None = 24.0, publication_lag_days: int = 35):
    data, meta = f.get(FRED_CSV.format(sid=sid), f"fred/{sid}.csv", max_age_hours=max_age_hours)
    df = pd.read_csv(io.BytesIO(data))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna()
    df["known_at"] = df["date"] + pd.offsets.MonthEnd(0) + pd.Timedelta(days=publication_lag_days)
    lic = "vendor-derived-only" if sid in VENDOR_SERIES else "public-domain"
    title = fred_title(f, sid)
    prov = provenance_from_meta(f"fred.{sid}", "FRED, Federal Reserve Bank of St. Louis", lic, meta,
                                time_semantics=f"observation date = period start; known_at = month end + {publication_lag_days} days (assumed)",
                                notes=title or "")
    return df.reset_index(drop=True), prov


def fred_title(f: Fetcher, sid: str) -> str | None:
    try:
        html, _ = f.get(FRED_PAGE.format(sid=sid), f"fred/{sid}.html", max_age_hours=24 * 30)
    except Exception:  # noqa: BLE001 - the title is cosmetic
        return None
    m = re.search(rb"<title>(.*?)</title>", html, re.S)
    if not m:
        return None
    t = m.group(1).decode("utf-8", "replace")
    t = re.sub(r"\s*\|\s*FRED\s*\|.*$", "", t).strip()
    return t


def fetch_gz_spread(f: Fetcher, max_age_hours: float | None = 24.0 * 7):
    """Gilchrist-Zakrajsek credit spread and excess bond premium (monthly, percentage points)."""
    data, meta = f.get(GZ_URL, "fed/ebp_csv.csv", max_age_hours=max_age_hours)
    df = pd.read_csv(io.BytesIO(data))
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    df["known_at"] = df["date"] + pd.offsets.MonthEnd(0) + pd.Timedelta(days=45)
    prov = provenance_from_meta("fed.gz_spread", "Board of Governors of the Federal Reserve System (Favara et al., "
                                "FEDS Notes 2016; Gilchrist & Zakrajsek 2012)", "public-domain", meta,
                                time_semantics="monthly average; updated with a lag, known_at = month end + 45 days (assumed)")
    return df, prov


def fetch_treasury_10y(f: Fetcher, years) -> tuple[pd.DataFrame, list]:
    """Daily 10-year par yield (percent) from the U.S. Treasury daily yield curve CSVs."""
    frames, provs = [], []
    for y in years:
        data, meta = f.get(TREASURY_URL.format(year=y), f"treasury/par_{y}.csv",
                           max_age_hours=24.0 if y >= pd.Timestamp.today().year else None)
        df = pd.read_csv(io.BytesIO(data))
        df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
        frames.append(df[["Date", "10 Yr"]].rename(columns={"Date": "date", "10 Yr": "y10"}))
        provs.append(provenance_from_meta(f"treasury.par_curve.{y}", "U.S. Department of the Treasury", "public-domain",
                                          meta, time_semantics="end-of-day par yields; known the same evening"))
    out = pd.concat(frames).dropna().sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return out, provs


def monthly_to_yoy(df: pd.DataFrame, col: str = "value") -> pd.DataFrame:
    """Year-over-year percent change of a monthly level series (keeps known_at of the later month)."""
    d = df.set_index("date").sort_index()
    yoy = 100.0 * (d[col] / d[col].shift(12) - 1.0)
    out = pd.DataFrame({"date": d.index, "value": yoy.values, "known_at": d["known_at"].values})
    return out.dropna().reset_index(drop=True)


def monthly_to_quarterly(df: pd.DataFrame, how: str = "sum") -> pd.DataFrame:
    d = df.set_index("date").sort_index()
    q = d["value"].resample("QE").agg(how)
    n = d["value"].resample("QE").count()
    k = d["known_at"].resample("QE").max()
    out = pd.DataFrame({"date": q.index, "value": q.values, "known_at": k.values, "n": n.values})
    return out[out["n"] == 3].drop(columns="n").reset_index(drop=True)


def log_diff(x: pd.Series) -> pd.Series:
    return np.log(x).diff()
