# Financial Time Machine

**When did a company's economics, a market's behaviour or an asset's statistical properties change - and what
could you have known at the time?**

A research laboratory for structural-change detection in financial time series. Every algorithm is implemented
from scratch in NumPy (CUSUM, Page-Hinkley, the SPRT and Shiryaev-Roberts procedures, likelihood-ratio tests,
Bayesian online change-point detection with six conjugate models, PELT and friends, Fearnhead's exact Bayesian
segmentation, hidden semi-Markov models), derived step by step in a tutorial, and checked against brute-force
enumeration, exact results or production libraries. It is applied **point in time** to company fundamentals from
SEC filings, industry orders, shipments and prices, volatility, trading volume, correlations and credit spreads,
and evaluated in pre-registered experiments.

[Interactive terminal](https://rasmuscodes.github.io/apps/financial-time-machine/) ·
[Project page](https://rasmuscodes.github.io/projects/financial-time-machine/) ·
[Research report](docs/REPORT.md) · [Mathematical tutorial](docs/tutorial/README.md) ·
[Pre-registration](docs/PREREGISTRATION.md)

<!-- RESULTS:START -->
<!-- RESULTS:END -->

## What is inside

| Part | Where | What it does |
|---|---|---|
| Detectors | `src/ftm/detectors/` | CUSUM (tabular, log-likelihood ratio, self-starting) with exact ARL; Page-Hinkley; SPRT with exact OC/ASN, Shiryaev-Roberts, Shiryaev; likelihood-ratio tests (GLR profiles, CUSUM-KS, Chow, sup-F with Andrews critical values, OLS-CUSUM, window-limited GLR); BOCPD with Gaussian, Normal-Inverse-Gamma, variance, Poisson, regression and Inverse-Wishart models; optimal partitioning, PELT, binary segmentation, segment neighbourhood; Fearnhead's exact posterior; Gaussian HSMM (forward-backward with censoring, EM, Viterbi); rolling-window baselines |
| Data | `src/ftm/data/` | point-in-time SEC XBRL extraction (first-reported and as-of values, derived quarters, tag splicing with agreement checks), dimensional XBRL (customer concentration), FRED / Federal Reserve / Treasury / market connectors, CSV upload, provenance records |
| Company monitor | `src/ftm/monitor.py`, `alerts.py`, `pipeline.py` | per series: process estimate, online detection replayed at filing dates, hindsight segmentation, alerts with magnitude, before/after comparison and evidence, classification into economically meaningful change vs statistical anomaly, "time machine" replay |
| Experiments | `src/ftm/experiments/`, `scripts/run_experiments.py` | E1-E8 on simulated data with known truth, R1-R3 on real data, all pre-registered |
| Terminal | `web/` | static research terminal: monitor with time-machine slider, detector lab with CSV upload, streaming demo, experiments, interactive mathematics; detectors re-implemented in JavaScript and checked against Python |
| Service | `src/ftm/api.py`, `src/ftm/cli.py` | REST API (FastAPI) and the `ftm` command line |
| Docs | `docs/` | [tutorial](docs/tutorial/README.md), [report](docs/REPORT.md), [data](docs/DATA.md), [API and schemas](docs/API.md), [pre-registration](docs/PREREGISTRATION.md) |

## How the implementations are checked

| Implementation | Reference | Test |
|---|---|---|
| BOCPD run-length posterior (three models) | enumeration of all $2^{n-1}$ segmentations | identical to $10^{-6}$ at every step |
| Fearnhead change probabilities and evidence | enumeration | identical to $10^{-12}$; evidence equals BOCPD's |
| PELT, optimal partitioning, segment neighbourhood, binary segmentation | `ruptures` (Pelt l2/normal, Dynp, Binseg) | identical change points |
| Page-Hinkley | `river.drift.PageHinkley` | identical alarm indices, three settings |
| HSMM with geometric durations | `hmmlearn` GaussianHMM | log-likelihood to $10^{-8}$, posteriors, Viterbi path |
| OLS-CUSUM | `statsmodels` `breaks_cusumolsresid` | statistic and p-value to 12 digits |
| CUSUM ARL | Brook-Evans Markov chain, Monte Carlo, published values (465 / 168) | within 1% |
| SPRT operating characteristics | exact absorbing Markov chain, simulation | within simulation error |
| sup-F critical values | Andrews (1993) table | within 6% (simulation) |
| Browser engine (JavaScript) | Python golden values | 34 checks, errors around $10^{-14}$ |

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                              # no downloads needed
ftm detect my_series.csv --freq quarterly --materiality 2
```

Rebuild everything from the public sources:

```bash
export FTM_GENERIC_UA=1                 # or set SEC_USER_AGENT="Your Name you@domain" (SEC's request)
python scripts/fetch_data.py            # SEC, FRED, Federal Reserve, Treasury, market data -> data/ (git-ignored)
python scripts/calibrate_monitor.py     # alarm thresholds on simulated no-change data
python scripts/run_monitors.py          # 130 series, about a minute
python scripts/run_experiments.py --exp all
python scripts/make_figures.py && python scripts/make_report_figures.py
python scripts/export_integrations.py && python scripts/export_web.py
```

Open the terminal locally: `cd web && python -m http.server 8841`, then http://127.0.0.1:8841/.

## Data and what is published

U.S. government data (SEC, Census, BLS, Treasury, Federal Reserve) are published in full in `results/` with accession
numbers or source URLs. Market prices from a third-party source are used locally; only derived statistics (realised
volatility, abnormal volume, rolling correlations, detector outputs) are published, and Moody's spreads only as
detector outputs. `data/` is not in the repository. Details: [docs/DATA.md](docs/DATA.md).

Results are labelled by data class: **synthetic** (simulated, known truth), **historical** (real data replayed point in
time), **backtest** (historical simulation of a trading rule with costs). Nothing here is a live signal or investment
advice.

## Integration

Machine-readable metadata in [`project.json`](project.json) and [`rts.yaml`](rts.yaml); output schemas in
[`schemas/`](schemas); every experiment writes `result.json` (with commit, source hash, seeds and table hashes) and a
`qros-run.json` manifest for [quant-research-os](https://github.com/RasmusCodes/quant-research-os);
`results/rts_experiments.json` feeds the RTS quant terminal. The project needs neither to run.

## Licence

MIT. Data remain subject to their publishers' terms.
