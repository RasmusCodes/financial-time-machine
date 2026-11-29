"""Download every input into data/ (git-ignored) and record provenance.

    python scripts/fetch_data.py [--offline] [--only sec,fred,gz,treasury,market]

Outputs (data/processed/):
  fundamentals.parquet   SEC metrics, long: ticker, metric, period_end, value, known_at, detail (JSON)
  concepts.parquet       SEC concepts as first reported (revenue, cogs, ...) with accession numbers
  fred.parquet           FRED series, long: series_id, date, value, known_at
  gz.parquet             Gilchrist-Zakrajsek spread and excess bond premium (monthly)
  treasury_10y.parquet   daily 10-year par yield
  market_daily.parquet   Yahoo daily OHLCV + adjusted close (third-party: stays local)
  provenance.jsonl       one record per download (URL, time, SHA-256, licence, timing semantics)

User-Agent: FTM_GENERIC_UA=1 sends a generic client name everywhere; otherwise SEC_USER_AGENT is used for sec.gov.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ftm.data import fred as fredmod  # noqa: E402
from ftm.data import market, sec  # noqa: E402
from ftm.data.http import Fetcher  # noqa: E402
from ftm.data.provenance import ProvenanceLog  # noqa: E402
from ftm.data.universe import load_universe  # noqa: E402

DATA = ROOT / "data"
RAW = DATA / "raw"
PROC = DATA / "processed"


def fetch_sec(f: Fetcher, log: ProvenanceLog, uni: dict):
    metrics, concepts = [], []
    for c in uni["companies"]:
        cf, prov = sec.fetch_companyfacts(f, c["cik"], c["ticker"], max_age_hours=None if f.offline else 24.0)
        log.add(prov)
        panel = sec.quarterly_panel(cf)
        m = sec.company_metrics(panel, c["ticker"])
        excl = set(c.get("exclude_metrics", []))
        m = m[~m["metric"].isin(excl)]
        metrics.append(m)
        concepts.append(sec.concept_table(panel, c["ticker"]))
        splice = {k: v.splice_log for k, v in panel.items()}
        (PROC / "splice_logs").mkdir(parents=True, exist_ok=True)
        (PROC / "splice_logs" / f"{c['ticker']}.json").write_text(json.dumps(splice, indent=1, default=str), encoding="utf-8")
        print(f"  SEC {c['ticker']:5s} metrics {len(m):4d} rows", flush=True)
    mm = pd.concat(metrics, ignore_index=True)
    mm["detail"] = mm["detail"].map(lambda d: json.dumps(d, default=str))
    mm.to_parquet(PROC / "fundamentals.parquet", index=False)
    pd.concat(concepts, ignore_index=True).to_parquet(PROC / "concepts.parquet", index=False)


def fetch_fred(f: Fetcher, log: ProvenanceLog, uni: dict):
    ids = set()
    for c in uni["companies"]:
        for v in (c.get("industry") or {}).values():
            ids.add(v["fred"])
    ids |= set(uni["markets"]["macro_credit"].get("fred", []))
    frames = []
    for sid in sorted(ids):
        df, prov = fredmod.fetch_fred(f, sid, max_age_hours=None if f.offline else 24.0)
        log.add(prov)
        frames.append(df.assign(series_id=sid, title=prov.notes))
        print(f"  FRED {sid:18s} {len(df):6d} rows  {prov.notes[:70]}", flush=True)
    pd.concat(frames, ignore_index=True).to_parquet(PROC / "fred.parquet", index=False)


def fetch_gz(f: Fetcher, log: ProvenanceLog):
    df, prov = fredmod.fetch_gz_spread(f, max_age_hours=None if f.offline else 24.0 * 7)
    log.add(prov)
    df.to_parquet(PROC / "gz.parquet", index=False)
    print(f"  GZ spread {len(df)} months {df['date'].min():%Y-%m}..{df['date'].max():%Y-%m}", flush=True)


def fetch_treasury(f: Fetcher, log: ProvenanceLog, start: int = 1990):
    years = range(start, pd.Timestamp.today().year + 1)
    df, provs = fredmod.fetch_treasury_10y(f, years)
    for p in provs:
        log.add(p)
    df.to_parquet(PROC / "treasury_10y.parquet", index=False)
    print(f"  Treasury 10y {len(df)} days {df['date'].min():%Y-%m-%d}..{df['date'].max():%Y-%m-%d}", flush=True)


def fetch_market(f: Fetcher, log: ProvenanceLog, uni: dict):
    syms = [c["ticker"] for c in uni["companies"]]
    m = uni["markets"]
    syms += m["benchmarks"] + m["bonds"] + m["credit_etfs"]
    frames = []
    for s in dict.fromkeys(syms):
        df, prov = market.fetch_daily(f, s, max_age_hours=None if f.offline else 20.0)
        log.add(prov)
        frames.append(df.assign(symbol=s))
        print(f"  Yahoo {s:5s} {len(df):6d} days {df['date'].min():%Y-%m-%d}..{df['date'].max():%Y-%m-%d}", flush=True)
    pd.concat(frames, ignore_index=True).to_parquet(PROC / "market_daily.parquet", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use cached raw files only")
    ap.add_argument("--only", default="sec,fred,gz,treasury,market")
    a = ap.parse_args()
    PROC.mkdir(parents=True, exist_ok=True)
    f = Fetcher(RAW, min_interval=0.35, offline=a.offline)
    log = ProvenanceLog(DATA)
    uni = load_universe()
    parts = a.only.split(",")
    if "sec" in parts:
        fetch_sec(f, log, uni)
    if "fred" in parts:
        fetch_fred(f, log, uni)
    if "gz" in parts:
        fetch_gz(f, log)
    if "treasury" in parts:
        fetch_treasury(f, log)
    if "market" in parts:
        fetch_market(f, log, uni)
    print("provenance records:", len(log.latest()))


if __name__ == "__main__":
    main()
