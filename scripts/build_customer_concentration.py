"""Build the customer-concentration example CSV (src/ftm/data/examples/customer_concentration_optical.csv).

Two sources, same output:
  --from-export PATH   a table of dimensional ConcentrationRiskPercentage1 facts already extracted from SEC XBRL
                       instances (columns company_id, period_start, period_end, value, dims, accession, filed)
  --from-sec           fetch each filing's instance from www.sec.gov (requires SEC_USER_AGENT with a contact)

Every output row cites the accession number of the filing that first reported it, so any value can be checked at
https://www.sec.gov/Archives/edgar/data/<cik>/<accession without dashes>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ftm.data.http import Fetcher  # noqa: E402
from ftm.data.universe import company  # noqa: E402
from ftm.data.xbrl_dims import concentration_series, parse_instance  # noqa: E402

OUT = ROOT / "src" / "ftm" / "data" / "examples" / "customer_concentration_optical.csv"
TICKERS = ["AAOI", "COHR", "LITE"]


def from_export(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["company_id"].isin(TICKERS)]
    facts = df.rename(columns={"company_id": "entity", "period_start": "start", "period_end": "end"})
    return concentration_series(facts[["entity", "start", "end", "value", "dims", "accession", "filed"]])


def from_sec(cache: str) -> pd.DataFrame:
    if not os.environ.get("SEC_USER_AGENT"):
        raise SystemExit("set SEC_USER_AGENT (e.g. 'Your Name you@domain') to read www.sec.gov filings")
    f = Fetcher(cache, min_interval=0.2)
    rows = []
    for t in TICKERS:
        cik = int(company(t)["cik"])
        sub, _ = f.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", f"sec/submissions_{cik}.json", 24)
        recent = json.loads(sub)["filings"]["recent"]
        for accn, form, filed in zip(recent["accessionNumber"], recent["form"], recent["filingDate"]):
            if form not in ("10-Q", "10-K"):
                continue
            nodash = accn.replace("-", "")
            idx, _ = f.get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{nodash}/index.json",
                           f"sec/filings/{nodash}_index.json", None)
            items = json.loads(idx)["directory"]["item"]
            inst = [i["name"] for i in items if i["name"].endswith("_htm.xml")] or \
                   [i["name"] for i in items if i["name"].endswith(".xml") and "_" not in i["name"]]
            if not inst:
                continue
            xml, _ = f.get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{nodash}/{inst[0]}",
                           f"sec/filings/{nodash}_{inst[0]}", None)
            facts = parse_instance(xml)
            if facts.empty:
                continue
            rows.append(facts.assign(entity=t, accession=accn, filed=filed))
    if not rows:
        return pd.DataFrame()
    return concentration_series(pd.concat(rows, ignore_index=True))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--from-export")
    g.add_argument("--from-sec", action="store_true")
    ap.add_argument("--cache", default=str(ROOT / "data" / "raw"))
    a = ap.parse_args()
    out = from_export(a.from_export) if a.from_export else from_sec(a.cache)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["known_at"] = pd.to_datetime(out["known_at"]).dt.strftime("%Y-%m-%d")
    out.to_csv(OUT, index=False, lineterminator="\n")
    print(out.groupby(["entity", "series"]).agg(n=("value", "size"), first=("date", "min"), last=("date", "max"),
                                                lo=("value", "min"), hi=("value", "max")).to_string())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
