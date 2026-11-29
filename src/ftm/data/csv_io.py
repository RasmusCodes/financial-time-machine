"""Manual CSV upload: validation and normalisation to the internal long format.

Accepted layouts
----------------
Long:  date, value[, series][, entity][, known_at][, source][, unit]
Wide:  date, <series 1>, <series 2>, ...       (one column per series)

* ``date`` is the period the value describes (e.g. quarter end). ``known_at`` is when the value became public; if
  absent it is assumed equal to ``date`` and a warning says so (that assumption is optimistic for fundamentals).
* Values must be numeric; blank cells are dropped; duplicates of (entity, series, date) are rejected unless they
  differ in known_at (then they are revisions, and the earliest is the first-reported value).
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

REQUIRED = {"date"}


class CSVValidationError(ValueError):
    pass


def read_series_csv(src, default_series: str = "series", default_entity: str = "upload") -> tuple[pd.DataFrame, list[str]]:
    """Parse a CSV (path, bytes or text). Returns the long frame and a list of warnings."""
    if isinstance(src, (bytes, bytearray)):
        df = pd.read_csv(io.BytesIO(src))
    elif isinstance(src, str) and "\n" in src:
        df = pd.read_csv(io.StringIO(src))
    else:
        df = pd.read_csv(src)
    warnings: list[str] = []
    cols = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=cols)
    if "date" not in df.columns:
        for alt in ("period_end", "period", "timestamp", "time"):
            if alt in df.columns:
                df = df.rename(columns={alt: "date"})
                break
    if not REQUIRED.issubset(df.columns):
        raise CSVValidationError("CSV needs a 'date' column (or period_end/period/timestamp)")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad = int(df["date"].isna().sum())
    if bad:
        warnings.append(f"{bad} rows with unparseable dates dropped")
        df = df.dropna(subset=["date"])
    if "value" in df.columns:
        long = df.copy()
        if "series" not in long.columns:
            long["series"] = default_series
    else:
        value_cols = [c for c in df.columns if c not in {"date", "known_at", "entity", "source", "unit"}]
        if not value_cols:
            raise CSVValidationError("no value columns found")
        long = df.melt(id_vars=[c for c in ("date", "known_at", "entity") if c in df.columns], value_vars=value_cols,
                       var_name="series", value_name="value")
    if "entity" not in long.columns:
        long["entity"] = default_entity
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    nn = int(long["value"].isna().sum())
    if nn:
        warnings.append(f"{nn} blank or non-numeric values dropped")
    long = long.dropna(subset=["value"])
    if not np.all(np.isfinite(long["value"])):
        raise CSVValidationError("infinite values present")
    if "known_at" in long.columns:
        long["known_at"] = pd.to_datetime(long["known_at"], errors="coerce")
        miss = long["known_at"].isna()
        if miss.any():
            warnings.append(f"{int(miss.sum())} rows without known_at: assumed known at their date")
            long.loc[miss, "known_at"] = long.loc[miss, "date"]
        early = long["known_at"] < long["date"]
        if early.any():
            warnings.append(f"{int(early.sum())} rows are 'known' before the period they describe (check the data)")
    else:
        long["known_at"] = long["date"]
        warnings.append("no known_at column: values assumed public at their date (optimistic for fundamentals)")
    dup = long.duplicated(subset=["entity", "series", "date", "known_at"], keep=False)
    if dup.any():
        raise CSVValidationError(f"{int(dup.sum())} duplicate (entity, series, date, known_at) rows")
    long = long.sort_values(["entity", "series", "date", "known_at"]).reset_index(drop=True)
    n_rev = int(long.duplicated(subset=["entity", "series", "date"]).sum())
    if n_rev:
        warnings.append(f"{n_rev} revised values found; the first-reported value is used for point-in-time analysis")
    keep = [c for c in ("entity", "series", "date", "value", "known_at", "source", "unit") if c in long.columns]
    return long[keep], warnings


def first_reported(long: pd.DataFrame) -> pd.DataFrame:
    return long.sort_values("known_at").groupby(["entity", "series", "date"], as_index=False).first()
