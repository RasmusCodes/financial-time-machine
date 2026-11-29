"""Run the pre-registered experiments.

    python scripts/run_experiments.py --exp all            (E1-E8 synthetic, R1-R3 real data)
    python scripts/run_experiments.py --exp E2,E5 --quick  (small replication counts, for testing)

FTM_WORKERS sets the number of worker processes (default 4).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ftm.experiments import real, synthetic  # noqa: E402

ALL = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "R1", "R2", "R3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    want = ALL if a.exp == "all" else [e.strip().split("-")[0] for e in a.exp.split(",")]
    thr_file = ROOT / "results" / "experiments" / "thresholds_e2.json"
    t0 = time.time()
    thresholds = None
    if "E1" in want or "E2" in want:
        out = synthetic.run_e1_e2(quick=a.quick)
        thresholds = out["thresholds"]
        thr_file.parent.mkdir(parents=True, exist_ok=True)
        thr_file.write_text(json.dumps(thresholds, indent=1), encoding="utf-8")
        print(f"E1/E2 done ({time.time() - t0:.0f}s)", flush=True)
    if thresholds is None and thr_file.exists():
        thresholds = json.loads(thr_file.read_text(encoding="utf-8"))
    if "E3" in want or "E4" in want:
        synthetic.run_e3_e4(thresholds, quick=a.quick)
        print(f"E3/E4 done ({time.time() - t0:.0f}s)", flush=True)
    if "E5" in want:
        synthetic.run_e5(thresholds, quick=a.quick)
        print(f"E5 done ({time.time() - t0:.0f}s)", flush=True)
    if "E6" in want or "E7" in want:
        synthetic.run_e6_e7(quick=a.quick)
        print(f"E6/E7 done ({time.time() - t0:.0f}s)", flush=True)
    if "E8" in want:
        synthetic.run_e8(quick=a.quick)
        print(f"E8 done ({time.time() - t0:.0f}s)", flush=True)
    pv = {}
    if "R1" in want:
        pv.update(real.run_r1()[1])
        print(f"R1 done ({time.time() - t0:.0f}s)", flush=True)
    if "R2" in want:
        pv.update(real.run_r2()[1])
        print(f"R2 done ({time.time() - t0:.0f}s)", flush=True)
    if "R3" in want:
        pv.update(real.run_r3()[1])
        print(f"R3 done ({time.time() - t0:.0f}s)", flush=True)
    if pv:
        print("p-values:", json.dumps(pv))


if __name__ == "__main__":
    main()
