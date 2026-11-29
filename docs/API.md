# APIs and output schemas

The project runs on its own: no central platform is needed. Other systems can read its outputs (files below), call
the Python API, or call the REST service.

## Files (machine-readable outputs)

| Path | Schema | Content |
|---|---|---|
| `project.json` | - | project metadata: version, entry points, detectors, data sources, outputs, licence classes |
| `rts.yaml` | RTS quant terminal manifest | name, category, companies, data sources, outputs |
| `results/monitor/index.json` | `ftm.monitor-index/1` | one row per monitored series: counts of alerts by label, current regime, latest alert |
| `results/monitor/series/<entity>__<metric>.json` | [`schemas/monitor-series.schema.json`](../schemas/monitor-series.schema.json) | full monitor output with alerts ([`alert.schema.json`](../schemas/alert.schema.json)) |
| `results/monitor/alerts.csv` / `.json` | flat | every alert: entity, metric, dates, label, magnitude, title |
| `results/experiments/<ID>/result.json` | [`schemas/experiment.schema.json`](../schemas/experiment.schema.json) | settings, seeds, code commit and source hash, verdicts, metrics, table hashes |
| `results/experiments/<ID>/*.csv` | per table | experiment tables |
| `results/experiments/<ID>/qros-run.json` | `qros.run-manifest/1` | for `qros ingest` (quant-research-os) |
| `results/rts_experiments.json` | RTS SDK format | experiment summaries for the RTS quant terminal |
| `results/calibration/monitor_thresholds.json` | `ftm.calibration/1` | alarm thresholds and the ARL0 they achieve on simulated data |

Every result carries `model_version`, timestamps, an experiment or run id, and data provenance (dataset ids with
SHA-256 of the raw downloads). Data classes are explicit: `synthetic`, `historical` (real data replayed point in time),
`backtest` (historical simulation of a trading rule with costs). Nothing is a live signal.

## Python

```python
from ftm.detectors import bocpd, NormalInverseGamma, ConstantHazard, pelt, NormalMeanVarCost, penalty
r = bocpd(x, NormalInverseGamma(0, 0.1, 2, 1), ConstantHazard(100), window=5, threshold=0.5)
r.rl_posterior, r.recent_prob, r.alarms, r.locations, r.log_evidence

from ftm.upload import monitor_values, monitor_csv
res = monitor_values(values, dates, known_at, freq="quarterly", materiality=2.0)   # monitor any series
res = monitor_csv(open("my.csv", "rb").read(), freq="monthly")                    # long or wide CSV

from ftm.monitor import SeriesInput, monitor_series                              # full control
```

## Command line

```
ftm detect my.csv --freq quarterly --materiality 2 --out result.json
ftm fetch            # download data (FTM_GENERIC_UA=1 for a generic client name)
ftm monitor          # run the company monitor on all series
ftm experiments --exp all
ftm export-web       # refresh web/data for the terminal
ftm serve --port 8830
```

## REST (`ftm serve`, FastAPI; interactive docs at `/docs`)

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `/health` | - | status, versions, whether monitor results exist |
| GET | `/meta` | - | `project.json` |
| GET | `/series` | - | monitor index |
| GET | `/series/{entity}/{metric}` | - | one monitor result |
| GET | `/alerts` | `entity`, `metric`, `label` | filtered alerts |
| GET | `/experiments` | - | experiment summaries and verdicts |
| POST | `/detect` | `{"values": [...], "detector": "bocpd"|"cusum"|"self_starting_cusum"|"page_hinkley"|"pelt", "params": {...}}` | statistic path, alarms, change locations |
| POST | `/monitor` | `{"values": [...], "dates": [...], "known_at": [...], "freq": "quarterly", "materiality": 2.0}` | a full monitor result |
| POST | `/upload` | multipart CSV file; query `freq`, `model`, `materiality` | monitor results for each series in the file |

## CSV format for uploads

Long: `date,value[,series][,entity][,known_at]`. Wide: `date,<series 1>,<series 2>,...`. `date` is the period the
value describes; `known_at` is when it became public (defaults to `date`, with a warning). Revisions (same date, later
`known_at`) are allowed; the first-reported value is used.
