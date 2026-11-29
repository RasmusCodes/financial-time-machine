# Data

Everything is downloaded by `scripts/fetch_data.py` into `data/` (git-ignored) with a provenance record per file
(`data/provenance.jsonl`: dataset id, publisher, URL, retrieval time, SHA-256, licence class, what the timestamps
mean). Nothing is scraped from web pages; every source is an official API or file.

| Dataset | Publisher | Access | Licence class | Timing (`known_at`) | Used for |
|---|---|---|---|---|---|
| Company facts (XBRL) for CAT, FTAI, AAOI, COHR, LITE, NVDA, INTC, NFLX, CELH, AXON | SEC EDGAR | `data.sec.gov/api/xbrl/companyfacts` | public domain | filing date of the 10-Q/10-K that reported the value | revenue growth, margins, capex, cash conversion, inventory, backlog |
| Customer concentration (dimensional XBRL) | SEC EDGAR filings | XBRL instance documents (`www.sec.gov/Archives`, needs a declared User-Agent) | public domain | filing date | largest-customer share of revenue (AAOI, COHR, LITE) |
| Census M3 new orders and shipments (A33CNO, A33CVS, A34XNO, A34XVS, A34SVS, ANAPNO) | U.S. Census Bureau via FRED | `fred.stlouisfed.org/graph/fredgraph.csv` | public domain | month end + 35 days (assumed) | industry orders and shipments |
| Producer price indexes (PCU333120333120, PCU334413334413, PCU336412336412, PCU312111312111) | BLS via FRED | as above | public domain | month end + 35 days (assumed) | industry pricing |
| Moody's Baa minus 10-year Treasury (BAA10Y) | Moody's via FRED | as above | third party: detector outputs only | daily | credit spreads |
| Gilchrist-Zakrajsek credit spread and excess bond premium | Federal Reserve Board | `federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv` | public domain | month end + 45 days (assumed) | credit spreads since 1973 |
| Daily par yield curve (10-year) | U.S. Treasury | `home.treasury.gov` daily CSVs | public domain | same day | stock-bond correlation |
| Daily prices and volume (10 companies, SPY, TLT, IEF, HYG, LQD) | Yahoo Finance | chart API | third party: derived statistics only | after the close | realised volatility, abnormal volume, correlations, betas, R2 |

## Point-in-time handling of SEC data

See [tutorial chapter 9](tutorial/09_financial_practice.md) and `src/ftm/data/sec.py`. In short: every value keeps the
accession number and date of the filing that made it public; quarters missing as 3-month facts are derived from
year-to-date facts and dated by the later filing; tags are merged only when they agree on shared periods; growth uses
the year-ago value as known at the same filing date.

Known data limitations found while building:

* **FTAI** tags cost of sales for aerospace products only (from 2021) and no operating-income line; its gross margin,
  inventory days and cash conversion cycle are excluded (`exclude_metrics` in `config/companies.yaml`).
* **COHR** stops using the standard `OperatingIncomeLoss` element after June 2024; its operating margin ends there.
* **LITE** tags receivables in only 16 quarters, so its cash conversion cycle is short.
* **CAT** revenue includes Financial Products revenues without cost of goods sold, so its gross margin runs a few points
  above the machinery margin (consistently over time).
* Remaining performance obligations (backlog) are tagged by few companies (CAT, NVDA, AXON with enough history).
* FRED serves revised data; the assumed publication lag handles timing but not revisions.
* Yahoo's adjusted closes are vendor-adjusted for splits and dividends; FTAI's 2022 spin-off appears as a one-off return.

## What is published

* **In the repository:** code, the customer-concentration example CSV (SEC facts with accession numbers), monitor
  results and experiment results. Monitor files for SEC/Census/BLS/Treasury/Fed series include the observations;
  files for series built on Yahoo prices include only derived statistics; Moody's-based files include detector outputs only.
* **Not in the repository:** `data/` (raw downloads and processed stores). Rebuild with `python scripts/fetch_data.py`.

## User-Agent and privacy

`FTM_GENERIC_UA=1` makes every request use a generic client name. Without it, requests to sec.gov use
`SEC_USER_AGENT` if set (SEC asks automated clients to declare a contact). data.sec.gov answered the generic client
name for the company-facts calls made here; www.sec.gov filing documents need the declared User-Agent.
