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
## What I found

Hypotheses were pre-registered ([commit 8c7542f](docs/PREREGISTRATION.md)) before any experiment ran; one documented
amendment added a post-hoc BOCPD setting after a smoke test. Full numbers in the [report](docs/REPORT.md).

| Question | Answer |
|---|---|
| Does theory hold? (simulated, matched false-alarm rate ARL0 = 500) | Yes. CUSUM and Shiryaev-Roberts built for the true one-sd shift detect fastest (8.6 and 7.3 observations); the best detector that knows nothing in advance, a self-starting GLR, needs 10.0. |
| Is Bayesian online detection (BOCPD) better? | Not as registered: alarming on "a change in the last 10 observations" missed 13% of one-sd shifts and took 36.7 observations. A 50-observation window (post hoc) took 12.1 and gave the best online F1 with repeated changes (0.92 vs 0.54 for a two-window test). For correlation and beta breaks, two-window tests were faster in all four cases. |
| How fragile is calibration? | Very. Student-t(3) noise cut BOCPD's ARL0 from 500 to 54; AR(1) noise (phi 0.6) cut every detector's to 12-38. Prewhitening restored it (434-535); Huber clipping restored it under heavy tails at a speed cost. |
| HSMM vs HMM? | The HSMM recovered regime durations (58 vs a true 60; HMM 45) but did not segment better (boundary F1 0.77 vs 0.84). |
| Do "economically meaningful" alerts on fundamentals persist? (10 companies, filings replayed at filing dates) | 70% held over the next four quarters (212 of 303) vs 10% of statistical anomalies and a 53% base rate. But a naive rule (last 2 quarters vs previous 8) held 63% of the time with 75% more flags (post hoc): the machinery adds dated, evidenced alerts and a modest reliability gain, not new information. |
| Volatility regimes for trading? (SPY backtest 2016-2026, costs) | No edge: BOCPD forecasts tied EWMA (p = 0.62) and lost to GARCH; volatility targeting with any forecaster gave net Sharpe 0.83-0.91 vs 0.84 buy-and-hold, with no significant difference between forecasters. |
| Stock-bond correlation regimes? | BOCPD's density forecasts beat a rolling 52-week Gaussian (p = 0.008; 0.025 after Holm), and a post-hoc check attributes the gain to regime adaptation rather than fat tails. |

What failed is reported as prominently as what worked: see section 5 of the report.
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

Run everything from the repository folder: `pip install -e` needs the folder that holds `pyproject.toml`.

macOS / Linux:

```bash
git clone https://github.com/RasmusCodes/financial-time-machine.git
cd financial-time-machine
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest                                              # no downloads needed
ftm detect src/ftm/data/examples/customer_concentration_optical.csv
```

Windows (PowerShell): call the virtual environment's programs by path. This needs no activation script (PowerShell
blocks those by default) and no `&&` (Windows PowerShell 5.1 does not have it).

```powershell
git clone https://github.com/RasmusCodes/financial-time-machine.git
cd financial-time-machine
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ftm.exe detect src\ftm\data\examples\customer_concentration_optical.csv
```

`ftm detect` runs the company monitor on any CSV with a `date` and a `value` column (optional: `series`, `entity`, and
`known_at`, the date each value became public). The example holds customer-concentration shares from SEC filings. For
your own series add `--freq annual|monthly|weekly` (default quarterly) and `--materiality`, the smallest change that
matters economically in the series' units (default: two robust noise standard deviations, a statistical threshold).

Rebuild everything from the public sources. In PowerShell, write `.\.venv\Scripts\python.exe` for `python` and set the
variable with `$env:FTM_GENERIC_UA = "1"`.

```bash
export FTM_GENERIC_UA=1                 # or set SEC_USER_AGENT="Your Name you@domain" (SEC's request)
python scripts/fetch_data.py            # SEC, FRED, Federal Reserve, Treasury, market data -> data/ (git-ignored)
python scripts/calibrate_monitor.py     # alarm thresholds on simulated no-change data
python scripts/run_monitors.py          # 130 series, about a minute
python scripts/run_experiments.py --exp all   # FTM_WORKERS processes (default 4); about 80 minutes with 6
python scripts/make_figures.py
python scripts/make_report_figures.py
python scripts/write_report.py          # docs/REPORT.md from the result files
python scripts/export_integrations.py
python scripts/export_web.py
```

Open the terminal locally: `python -m http.server 8841 --directory web`, then http://127.0.0.1:8841/.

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
