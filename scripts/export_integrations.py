"""Write results/rts_experiments.json (RTS quant terminal SDK format) from results/experiments/*/result.json.

    python scripts/export_integrations.py

Each experiment's qros run manifest (results/experiments/<ID>/qros-run.json) is written by the experiment itself.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results" / "experiments"

KIND = {"synthetic": "synthetic", "historical": "historical_analysis", "backtest": "historical_backtest"}


def main():
    items = []
    for rj in sorted(EXP.glob("*/result.json")):
        r = json.loads(rj.read_text(encoding="utf-8"))
        verdicts = r.get("verdicts", [])
        registered = [v for v in verdicts if "post-hoc" not in v["id"]]
        summary = "; ".join(f"{v['id']} {v['result']}" for v in registered) or "descriptive"
        metrics = {}
        for k, v in r.get("metrics", {}).items():
            if isinstance(v, (int, float)):
                metrics[k] = v
            elif isinstance(v, dict):
                for k2, v2 in v.items():
                    if isinstance(v2, (int, float)):
                        metrics[f"{k}.{k2}"] = v2
        p = r.get("metrics", {}).get("p_values")
        items.append({"name": f"{r['experiment_id']}: {r['title']}", "metrics": metrics,
                      "logged": r.get("finished_at"), "oos": r["data_class"] != "synthetic",
                      "costs": "stated" if r["data_class"] == "backtest" else None,
                      "result_kind": KIND.get(r["data_class"], r["data_class"]),
                      "period": r.get("settings", {}).get("test"),
                      "hypothesis": ", ".join(v["id"] for v in registered) or None,
                      "verdict": summary, "dataset": ", ".join(d.get("dataset", "") for d in r.get("data", [])) or "synthetic",
                      "p_values": p, "experiment_id": r["experiment_id"], "model_version": r.get("model_version")})
    out = ROOT / "results" / "rts_experiments.json"
    out.write_text(json.dumps(items, indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {out} ({len(items)} experiments)")


if __name__ == "__main__":
    main()
