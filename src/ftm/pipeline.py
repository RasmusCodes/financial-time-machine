"""Assemble every monitored series from data/processed and run the monitor on each.

Series built here
-----------------
company fundamentals   SEC metrics (revenue growth, margins, capex, cash conversion, inventory, backlog)
customers              top-customer share of revenue (cited CSV built from SEC XBRL instances)
industry               Census M3 orders and shipments, BLS producer prices (FRED), year-over-year
market (per company)   weekly realised volatility (log variance), abnormal dollar volume, correlation and beta
                       to SPY (weekly returns) - third-party prices: only derived statistics are exported
market-wide            Gilchrist-Zakrajsek credit spread (monthly), Moody's Baa-Treasury spread (weekly average),
                       stock-bond correlation (SPY weekly returns vs weekly changes in the 10-year Treasury yield)
"""
from __future__ import annotations

import hashlib
import json
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from . import MODEL_VERSION
from .data import market as mkt
from .data.csv_io import first_reported, read_series_csv
from .data.provenance import ProvenanceLog, utc_now
from .data.universe import load_universe
from .monitor import SeriesInput, _clean, load_metric_config, load_thresholds, monitor_series, summarise_alerts

FUND_METRICS = ["revenue_yoy", "gross_margin", "operating_margin", "capex_to_revenue", "cfo_to_revenue",
                "cash_conversion_cycle", "inventory_days", "rpo_yoy"]
DETECTOR_OUTPUTS_ONLY = {"credit_spread_baa"}     # Moody's via FRED: publish detector outputs only


LEVEL_KEYS = ("mean", "sd", "median", "mad_sd", "min", "max", "within_sd", "robust_noise_sd", "ar1_sd_levels")


def apply_publication_policy(res: dict) -> dict:
    """Remove third-party levels that may not be redistributed.

    For detector-outputs-only series nothing that reconstructs the level path is kept: no observations, no regime
    means (many short regimes would trace the series), no before/after levels. What remains: dates, change
    probabilities, run lengths, change dates and the size of each change (a difference).
    """
    if res.get("metric") in DETECTOR_OUTPUTS_ONLY:
        res.pop("derived_values", None)
        res["observations"] = [{k: o[k] for k in ("date", "known_at") if k in o} for o in res.get("observations", [])]
        for k in LEVEL_KEYS:
            (res.get("process") or {}).pop(k, None)
        hz = res.get("hindsight") or {}
        hz["segments"] = [{k: s[k] for k in ("start", "end", "n") if k in s} for s in hz.get("segments", [])]
        cur = res.get("current") or {}
        if isinstance(cur.get("latest_hindsight_change"), dict):
            cur["latest_hindsight_change"].pop("comparison", None)
        for a in res.get("alerts", []):
            a.get("evidence", {}).pop("observations", None)
            cmp_ = a.get("comparison", {})
            for side in ("before", "after"):
                cmp_.pop(side, None)
            c = a.get("classification", {})
            mag = c.get("magnitude")
            if mag is not None:
                verb = {"deterioration": "deteriorated", "improvement": "improved"}.get(c.get("assessment"), "shifted")
                a["title"] = f"Credit spreads shifted: {verb} {mag:+.2f} pp"
        res["values_withheld"] = ("third-party series (Moody's via FRED): levels are not published; only change dates, "
                                  "probabilities and change sizes")
    return res
INDUSTRY_KIND = {"orders": "industry_orders_yoy", "shipments": "industry_shipments_yoy", "pricing": "industry_ppi_yoy"}


def load_processed(data_dir: str | Path) -> dict:
    p = Path(data_dir) / "processed"
    out = {}
    for name in ("fundamentals", "fred", "gz", "treasury_10y", "market_daily"):
        f = p / f"{name}.parquet"
        if f.exists():
            out[name] = pd.read_parquet(f)
    return out


def _weekly(s: pd.Series, how="last") -> pd.Series:
    return getattr(s.resample("W-FRI"), how)().dropna()


def company_fundamental_series(ticker: str, proc: dict, company_cfg: dict) -> list[SeriesInput]:
    f = proc["fundamentals"]
    f = f[f["ticker"] == ticker]
    out = []
    excl = set(company_cfg.get("exclude_metrics", []))
    for m in FUND_METRICS:
        if m in excl:
            continue
        g = f[f["metric"] == m].sort_values("period_end")
        if g.empty:
            continue
        ev = [json.loads(d) if isinstance(d, str) else d for d in g["detail"]]
        out.append(SeriesInput(ticker, m, pd.DatetimeIndex(g["period_end"]), g["value"].to_numpy(float),
                               pd.DatetimeIndex(g["known_at"]), evidence=ev, source=f"sec.companyfacts.{ticker}",
                               licence="public-domain"))
    return out


def customer_series(ticker: str, company_cfg: dict) -> list[SeriesInput]:
    rel = company_cfg.get("customer_concentration")
    if not rel:
        return []
    path = resources.files("ftm").joinpath("data").joinpath(rel)
    with path.open("rb") as fh:
        long, _ = read_series_csv(fh.read())
    long = first_reported(long)
    out = []
    for series in ("customer_top1_share", "customer_top1_share_annual", "customer_group_share_annual"):
        g = long[(long["entity"] == ticker) & (long["series"] == series)].sort_values("date")
        if g.empty:
            continue
        ev = [{"source": s} for s in g["source"]]
        out.append(SeriesInput(ticker, series, pd.DatetimeIndex(g["date"]), g["value"].to_numpy(float),
                               pd.DatetimeIndex(g["known_at"]), evidence=ev, source="sec.xbrl.dimensional (examples CSV)",
                               licence="public-domain"))
    return out


def industry_series(proc: dict, uni: dict) -> list[SeriesInput]:
    fr = proc["fred"]
    seen, out = set(), []
    for c in uni["companies"]:
        for kind, spec in (c.get("industry") or {}).items():
            sid = spec["fred"]
            if sid in seen:
                continue
            seen.add(sid)
            g = fr[fr["series_id"] == sid].sort_values("date").set_index("date")
            yoy = 100.0 * (g["value"] / g["value"].shift(12) - 1.0)
            ok = yoy.notna()
            out.append(SeriesInput(f"FRED:{sid}", INDUSTRY_KIND[kind], pd.DatetimeIndex(yoy.index[ok]),
                                   yoy[ok].to_numpy(float), pd.DatetimeIndex(g["known_at"][ok]),
                                   source=f"fred.{sid}", licence="public-domain",
                                   label=f"{spec['label']}, year over year"))
    return out


def market_series_for(symbol: str, proc: dict, bench: str = "SPY") -> list[SeriesInput]:
    md = proc["market_daily"]
    d = md[md["symbol"] == symbol].sort_values("date")
    if d.empty:
        return []
    out = []
    r = mkt.daily_returns(d)
    rv = mkt.weekly_realised_vol(r)
    lic = "vendor-derived-only"
    src = f"yahoo.daily.{symbol}"
    wk = pd.DatetimeIndex(rv["week"])
    out.append(SeriesInput(symbol, "realized_vol", wk, rv["log_rv"].to_numpy(float), wk, source=src, licence=lic,
                           publish_values=True, extra={"vol_ann_pct": rv["vol_ann_pct"].round(2).tolist()}))
    av = mkt.abnormal_volume(d)
    w2 = pd.DatetimeIndex(av["week"])
    out.append(SeriesInput(symbol, "abnormal_volume", w2, av["abnormal"].to_numpy(float), w2, source=src,
                           licence=lic, publish_values=True))
    if symbol != bench:
        b = md[md["symbol"] == bench].sort_values("date")
        ra, rb = mkt.weekly_returns(d), mkt.weekly_returns(b)
        j = pd.concat([ra.rename("a"), rb.rename("b")], axis=1).dropna()
        wj = pd.DatetimeIndex(j.index)
        roll = mkt.rolling_corr_beta(j["a"], j["b"], 26).set_index("date")
        extra = {"rolling_26w_corr": roll["corr"].reindex(wj).round(4).tolist(),
                 "rolling_26w_beta": roll["beta"].reindex(wj).round(4).tolist()}
        X = j[["a", "b"]].to_numpy(float)
        out.append(SeriesInput(symbol, "corr_benchmark", wj, X, wj, source=f"{src},yahoo.daily.{bench}", licence=lic,
                               publish_values=False, extra=extra, label=f"Correlation of {symbol} with {bench} (weekly returns)"))
        out.append(SeriesInput(symbol, "beta_benchmark", wj, X, wj, source=f"{src},yahoo.daily.{bench}", licence=lic,
                               publish_values=False, extra=extra, label=f"Beta of {symbol} to {bench} (weekly returns)"))
    return out


def market_wide_series(proc: dict) -> list[SeriesInput]:
    out = []
    gz = proc["gz"].sort_values("date")
    col = "gz_spread" if "gz_spread" in gz.columns else [c for c in gz.columns if "spread" in c][0]
    out.append(SeriesInput("MARKET", "credit_spread_gz", pd.DatetimeIndex(gz["date"]), gz[col].to_numpy(float),
                           pd.DatetimeIndex(gz["known_at"]), source="fed.gz_spread", licence="public-domain"))
    fr = proc["fred"]
    baa = fr[fr["series_id"] == "BAA10Y"].set_index("date")["value"]
    if len(baa):
        w = _weekly(baa, "mean")
        wi = pd.DatetimeIndex(w.index)
        out.append(SeriesInput("MARKET", "credit_spread_baa", wi, w.to_numpy(float), wi, source="fred.BAA10Y",
                               licence="vendor-derived-only", publish_values=False))
    md = proc["market_daily"]
    spy = md[md["symbol"] == "SPY"].sort_values("date")
    ty = proc["treasury_10y"].set_index("date")["y10"]
    if len(spy) and len(ty):
        ra = mkt.weekly_returns(spy)
        dy = _weekly(ty, "last").diff().dropna()
        j = pd.concat([ra.rename("a"), dy.rename("b")], axis=1).dropna()
        wj = pd.DatetimeIndex(j.index)
        roll = mkt.rolling_corr_beta(j["a"], j["b"], 26).set_index("date")
        out.append(SeriesInput("MARKET", "stock_bond_corr", wj, j[["a", "b"]].to_numpy(float), wj,
                               source="yahoo.daily.SPY,treasury.par_curve", licence="vendor-derived-only",
                               publish_values=False, extra={"rolling_26w_corr": roll["corr"].reindex(wj).round(4).tolist()}))
    return out


def all_series(proc: dict, uni: dict | None = None) -> list[SeriesInput]:
    uni = uni or load_universe()
    out = []
    for c in uni["companies"]:
        out += company_fundamental_series(c["ticker"], proc, c)
        out += customer_series(c["ticker"], c)
        out += market_series_for(c["ticker"], proc, c.get("benchmark", "SPY"))
    out += industry_series(proc, uni)
    out += market_series_for("SPY", proc)
    out += market_wide_series(proc)
    return out


def provenance_for(source: str, prov: dict) -> list[dict]:
    recs = []
    for part in source.split(","):
        part = part.strip()
        hits = [v for k, v in prov.items() if k == part or k.startswith(part + ".")]
        for h in hits[:3]:
            recs.append({k: h.get(k) for k in ("dataset", "source", "url", "licence", "retrieved_at", "sha256",
                                                "time_semantics")})
    return recs


def run_all(data_dir: str | Path, out_dir: str | Path, thresholds_path: str | Path | None = None,
            only: list[str] | None = None, replay: bool = True) -> dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    proc = load_processed(data_dir)
    uni = load_universe()
    cfg = load_metric_config()
    thr = load_thresholds(thresholds_path)
    thr_hash = hashlib.sha256(Path(thresholds_path).read_bytes()).hexdigest() if thresholds_path and Path(thresholds_path).exists() else None
    prov = ProvenanceLog(data_dir).latest()
    run_id = "FTM-MON-" + utc_now()[:10]
    series_dir = out_dir / "series"
    series_dir.mkdir(parents=True, exist_ok=True)
    index, results = [], []
    for s in all_series(proc, uni):
        if only and s.entity not in only:
            continue
        try:
            res = monitor_series(s, thr, cfg, replay=replay)
        except Exception as e:  # noqa: BLE001 - one bad series must not stop the run
            res = {"entity": s.entity, "metric": s.metric, "status": f"error: {e}"}
        for k, v in (s.extra or {}).items():
            res.setdefault("derived", {})[k] = _clean(v)
        res = apply_publication_policy(res)
        res["run_id"] = run_id
        res["generated_at"] = utc_now()
        res["thresholds_sha256"] = thr_hash
        res["provenance"] = provenance_for(s.source, prov)
        fname = f"{s.entity.replace(':', '_')}__{s.metric}.json"
        (series_dir / fname).write_text(json.dumps(res, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        results.append(res)
        al = res.get("alerts", [])
        index.append({"file": f"series/{fname}", "entity": s.entity, "metric": s.metric, "label": res.get("label"),
                      "family": res.get("family"), "freq": res.get("freq"), "unit": res.get("unit"),
                      "licence": res.get("licence"), "n": res.get("n"), "status": res.get("status", "ok"),
                      "first": (res.get("dates") or [None])[0], "last": (res.get("dates") or [None])[-1],
                      "n_alerts": len(al),
                      "n_meaningful": sum(a["classification"]["label"] == "economically_meaningful" for a in al),
                      "n_anomaly": sum(a["classification"]["label"] == "statistical_anomaly" for a in al),
                      "n_pending": sum(a["classification"]["label"] == "pending" for a in al),
                      "latest_alert": al[-1]["title"] if al else None,
                      "latest_alert_date": al[-1]["change_date"] if al else None,
                      "current": res.get("current")})
        print(f"  {s.entity:14s} {s.metric:28s} n={res.get('n', 0):5d} alerts={len(al):3d} {res.get('status', '')}",
              flush=True)
    alerts = summarise_alerts([r for r in results if "alerts" in r])
    meta = {"schema": "ftm.monitor-index/1", "run_id": run_id, "generated_at": utc_now(), "model_version": MODEL_VERSION,
            "thresholds_sha256": thr_hash, "n_series": len(index), "series": index,
            "data_classes": {"historical": "real data replayed point in time; nothing here is a live signal"}}
    (out_dir / "index.json").write_text(json.dumps(meta, indent=1, allow_nan=False), encoding="utf-8")
    alerts.to_csv(out_dir / "alerts.csv", index=False, lineterminator="\n")
    (out_dir / "alerts.json").write_text(alerts.to_json(orient="records", indent=1), encoding="utf-8")
    return meta
