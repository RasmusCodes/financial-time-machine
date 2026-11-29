"""Command line: `ftm <command>`.

  ftm detect FILE.csv [--freq quarterly] [--model mean] [--materiality 2] [--out result.json]
  ftm monitor [--only NVDA,CAT]          run the company monitor on the downloaded data
  ftm fetch [--offline]                  download SEC, FRED, Federal Reserve, Treasury and market data
  ftm experiments --exp all|E2,R1 [--quick]
  ftm export-web                         write web/data for the terminal
  ftm serve [--port 8830]                REST API (needs the [api] extra)
"""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _script(name, argv):
    sys.argv = [name] + argv
    runpy.run_path(str(ROOT / "scripts" / name), run_name="__main__")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ftm", description="Financial Time Machine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect", help="monitor the series in a CSV file")
    d.add_argument("csv")
    d.add_argument("--freq", default="quarterly")
    d.add_argument("--model", default="mean")
    d.add_argument("--materiality", type=float, default=None)
    d.add_argument("--out", default=None)
    m = sub.add_parser("monitor")
    m.add_argument("--only", default=None)
    f = sub.add_parser("fetch")
    f.add_argument("--offline", action="store_true")
    e = sub.add_parser("experiments")
    e.add_argument("--exp", default="all")
    e.add_argument("--quick", action="store_true")
    sub.add_parser("export-web")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8830)
    s.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    if a.cmd == "detect":
        from .upload import monitor_csv
        res = monitor_csv(Path(a.csv).read_bytes(), freq=a.freq, model=a.model, materiality=a.materiality,
                          thresholds_path=ROOT / "results" / "calibration" / "monitor_thresholds.json")
        txt = json.dumps(res, indent=1, allow_nan=False)
        if a.out:
            Path(a.out).write_text(txt, encoding="utf-8")
        for s_ in res["series"]:
            print(f"{s_['entity']}/{s_['metric']}: n={s_.get('n')} alerts={len(s_.get('alerts', []))}")
            for al in s_.get("alerts", []):
                print(f"   {al['change_date']}  {al['classification']['label']:24s} {al['title']}")
        for w in res["warnings"]:
            print("warning:", w)
    elif a.cmd == "monitor":
        _script("run_monitors.py", ["--only", a.only] if a.only else [])
    elif a.cmd == "fetch":
        _script("fetch_data.py", ["--offline"] if a.offline else [])
    elif a.cmd == "experiments":
        _script("run_experiments.py", ["--exp", a.exp] + (["--quick"] if a.quick else []))
    elif a.cmd == "export-web":
        _script("export_web.py", [])
    elif a.cmd == "serve":
        import uvicorn

        from .api import create_app
        uvicorn.run(create_app(), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
