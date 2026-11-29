"""Run the company research module on every series (company, industry, market) point in time.

    python scripts/run_monitors.py [--only NVDA,CAT] [--no-replay]

Writes results/monitor/{index.json, alerts.csv, alerts.json, series/*.json}.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ftm.pipeline import run_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-replay", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    meta = run_all(ROOT / "data", ROOT / "results" / "monitor", ROOT / "results" / "calibration" / "monitor_thresholds.json",
                   only=a.only.split(",") if a.only else None, replay=not a.no_replay)
    print(f"{meta['n_series']} series in {time.time() - t0:.0f}s -> results/monitor/")


if __name__ == "__main__":
    main()
