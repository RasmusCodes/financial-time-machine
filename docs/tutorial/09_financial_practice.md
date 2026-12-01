# 9. Using change-point methods on financial data

The mathematics of chapters 1-8 is exact under its assumptions. Financial data break most of them. This chapter
lists what goes wrong and what the code does about it.

## Point in time: what was knowable, and when

A quarter's revenue is not known at the quarter's end; it is known when the 10-Q or 10-K is filed, typically 4-8
weeks later. Q4 is often reported only as the full year in the 10-K, and the 3-month figure has to be derived
(full year minus nine months). Companies restate comparatives, rename XBRL tags, and change segment definitions.

The data layer (`data/sec.py`):

* stamps every value with **known_at = filing date**; a derived quarter is known when the later of its inputs was filed;
* keeps every filing's version of every period, so a value can be read **as first reported** or **as of any date**;
* computes year-over-year growth from this quarter as first reported against the year-ago quarter **as known at the
  same filing date** (usually the company's own restated comparative);
* merges renamed tags only when they agree on shared periods, and refuses to splice a differently-defined tag (CAT's
  tiny `CostOfGoodsAndServicesSold` facts would otherwise have produced a 99.8% "gross margin" and a fake break);
* derives quarters across tags when a company renames a line mid-year (AAOI's capex in 2026).

The monitor then replays each series in filing order. An alert's dates are the filing dates at which the alarm, and
later the classification, became possible. The "time machine" view shows the hindsight segmentation as it would
have looked with the data available at any past date.

Macro series from FRED are the latest vintage (revised); `known_at` adds a conservative publication lag, and the
revision problem itself is a documented limitation (ALFRED vintages would remove it).

## Persistence and autocorrelation

Margins, growth rates (overlapping year-over-year comparisons), spreads and volatility are persistent. Detectors
calibrated on i.i.d. noise then fire too often (E4 measures by how much). Three answers are used:

1. **Model it.** For spreads, volatility and industry indicators the monitor uses AR(1) regimes
   ($y_t = a + b y_{t-1} + e_t$, Bayesian regression BOCPD): a change is a change in $(a, b, \sigma)$.
2. **Measure it.** Every series reports its within-regime lag-1 autocorrelation and a Ljung-Box p-value, so a user can
   see when the i.i.d. assumption is strained.
3. **Do not over-read alarms.** Persistence inflates *statistical* alarms; it does not by itself create large,
   persistent moves. That is why economic classification is a separate step.

## Statistical anomaly versus economically meaningful change

An alarm says the data no longer fit the old regime. Whether it matters is decided separately, with data available at
the decision date (`alerts.py`):

1. **Magnitude**: the change in the regime mean is at least the metric's materiality threshold (2 pp of gross margin,
   10 pp of revenue growth, 30% in volatility, 0.2 in correlation, ...), fixed in `config/metrics.yaml` before any
   result was seen.
2. **Persistence**: the new regime has lasted 2 quarters / 8 weeks / 3 months; until then the alert is *pending*.
3. **Robustness**: the shift survives replacing means by medians (outliers carry means, not medians), and the latest
   observations are not already back at the old level.

Experiment R1 tests out of sample whether this classification separates changes that persist from those that do not.

## Heavy tails and outliers

One-off charges (inventory write-downs, impairments, tax items) create single extreme quarters. Gaussian detectors
treat them as level shifts, and after absorbing them a regime's variance is inflated, which *masks* the next genuine
change for a while (NVIDIA's 2023 gross-margin rise was flagged three quarters late; see the report). Countermeasures: Student-t predictives in BOCPD (partial), the
robustness check above, Huber clipping (E3 measures the trade-off), and reading the evidence attached to every alert.

## Small samples

Ten to seventy quarterly observations per series. Consequences: thresholds are calibrated to a modest ARL0 (40
quarters, about one false alarm per decade under i.i.d. noise); priors are fitted on the first eight quarters only;
p-values come from Monte Carlo rather than asymptotics; every alert carries an interval for its magnitude.

## Many series, many alarms

Ten companies with eight fundamentals plus market and industry series is more than a hundred monitored series. Even
at an ARL0 of 40 quarters, several false alarms a year are expected across the panel. The monitor does not hide this:
alerts are reported per series with their classification, and R1 measures how often the "meaningful" ones held up.

## Third-party data

Prices and volumes come from a third-party source and are used locally. Only derived statistics (realised volatility,
abnormal volume, rolling correlations, detector outputs) are exported; Moody's spreads export detector outputs only.
SEC, Census, BLS, Treasury and Federal Reserve data are U.S. government works and are published in full with
accession numbers or source URLs.
