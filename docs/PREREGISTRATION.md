# Pre-registration

Written on 2026-11-29, before any experiment below was run and before any detection result on real data was
looked at. What had been seen at that point: the code's correctness tests, the monitor's threshold calibration on
simulated data, and descriptive ranges of the real input series (to check the data extraction). The commit that
adds this file precedes every result file in the repository.

Conventions used throughout:

* **ARL0** - average number of observations to the first false alarm when nothing changes. Detectors are compared
  at a **matched ARL0** (thresholds calibrated on simulated no-change paths from a separate seed range).
* **SADD** - steady-state detection delay: alarm time minus change time for the first alarm at or after the change
  (earlier false alarms, if any, do not stop the run; detectors restart by their own rules).
* Synthetic experiments use seeds 1,000,000 + i for calibration paths and 2,000,000 + i for evaluation paths.
* "Supported" means the stated criterion is met. Results that do not meet a criterion are reported as such.

## Synthetic experiments (the truth is known)

### E1 - Operating characteristics (delay versus false alarms)
For BOCPD, the self-starting CUSUM, the self-starting GLR and the two-window test, trace ARL0 against SADD over a
grid of thresholds for a one-standard-deviation mean shift (also 0.5 and 2). Descriptive; no hypothesis. These
curves back the threshold controls of the interactive terminal.

### E2 - Matched-ARL0 comparison across shift sizes (signal-to-noise)
Gaussian i.i.d. noise, change at t = 250, shift delta in {0.25, 0.5, 0.75, 1, 1.5, 2, 3} standard deviations,
300 replications each, ARL0 = 500. Detectors: BOCPD (unknown mean and variance), oracle CUSUM (k = 0.5, known
pre-change parameters), Shiryaev-Roberts (oracle, design shift 1), self-starting CUSUM, self-starting GLR,
Page-Hinkley, rolling z-score, two-window t-test.

* **H1** At delta = 1, both oracle procedures have a lower mean SADD than every non-oracle detector.
* **H2** At delta = 1, BOCPD's mean SADD is within 25% of the oracle CUSUM's.
* **H3** The rolling-window baselines have a higher mean SADD than BOCPD at every delta >= 0.5.
* **H4** At delta = 0.5, the self-starting GLR has a lower mean SADD than the self-starting CUSUM (k = 0.5).

### E3 - Heavy tails and outliers
Thresholds calibrated on Gaussian noise; no-change paths with Student-t(5), t(3) and 1% outliers of 6 sd.

* **H5** Under t(3) noise and under 1% outliers, the ARL0 of BOCPD and of the self-starting CUSUM falls below 50% of
  the nominal 500.
* **H6** Huber-clipped versions (clip at 3 robust sd, recalibrated on Gaussian noise) keep ARL0 >= 50% of nominal
  under t(3) and outliers, at a cost of at most 25% extra mean SADD at delta = 1 under Gaussian noise.

### E4 - Sensitivity to the assumed distribution
* **H7** AR(1) noise with phi = 0.6 cuts the ARL0 of every i.i.d.-calibrated detector below 20% of nominal;
  prewhitening with phi estimated on the first 100 observations restores ARL0 to >= 50% of nominal.
* GARCH(1,1) noise (alpha 0.08, beta 0.90): descriptive.
* BOCPD prior misspecification (expected regime length 25 ... 5,000 with the threshold of the calibrated setting;
  prior scale x0.25 and x4): descriptive.

### E5 - Multiple change points: precision and recall
200 series of 1,000 points, regimes of mean length 120 (at least 30), jumps of at least 0.75 sd; Gaussian, t(3)
and AR(1) phi = 0.5 noise. Online detectors at ARL0 = 500 (alarm counts as a detection within 60 points of a change);
offline segmentations with a 5-point tolerance.

* **H8** Under Gaussian noise, PELT (BIC) and Fearnhead's MAP segmentation reach F1 >= 0.80; binary segmentation is
  within 0.05 F1 of PELT.
* **H9** Online, BOCPD has a higher F1 than the two-window test under Gaussian noise.

### E6 - Volatility (variance) changes
Zero-mean Gaussian noise, variance ratio in {0.5, 2, 4} at t = 250, ARL0 = 500. BOCPD (variance model) versus a
CUSUM on log squared values (self-starting) and the two-window variance-ratio test; GARCH null descriptive.

* **H10** BOCPD has a lower mean SADD than the two-window variance-ratio test at every ratio.

### E7 - Correlation and relationship breaks
Correlation 0.2 -> 0.7 and 0.6 -> 0.0; regression slope 1.0 -> 1.5 and 1.0 -> 0.5 (unit-variance regressor and
noise); change at t = 250 (correlation: t = 300), ARL0 = 500.

* **H11** BOCPD (Inverse-Wishart / Bayesian regression) has a lower mean SADD than the two-window tests in all four cases.

### E8 - Hidden semi-Markov versus hidden Markov
Two states, negative-binomial durations (mean 60, dispersion 20), means 0 and 1.2, unit variances; 20 independent
train/test pairs of 2,000 points. Both fitted by EM on train, evaluated on test.

* **H12** The HSMM's test log-likelihood per observation exceeds the HMM's in at least 15 of 20 pairs, and its mean
  boundary F1 (Viterbi, 5-point tolerance) is higher.

## Real-data experiments

### R1 - Do "economically meaningful" alerts on company fundamentals persist?
Ten companies (CAT, FTAI, AAOI, COHR, LITE, NVDA, INTC, NFLX, CELH, AXON), quarterly SEC XBRL metrics, every
quarter replayed at its filing date with the calibrated monitor (no tuning on these data). Each alert is classified
at its decision date. It is **confirmed** if the mean of the four quarters after the decision date differs from the
pre-change regime mean by at least the materiality threshold, in the alert's direction. Alerts with fewer than four
later quarters are excluded.

* **H13** The confirmation rate of economically meaningful alerts exceeds that of statistical anomalies
  (one-sided Fisher exact test, p < 0.05).
* **H14** The confirmation rate of economically meaningful alerts exceeds the unconditional rate of material moves
  (share of company-quarters where the next four quarters' mean differs from the previous eight quarters' mean by at
  least the materiality threshold; one-sided binomial test, p < 0.05).
* Descriptive: detection delay against the hindsight segmentation, by metric.

### R2 - Volatility regimes in a systematic setting (S&P 500 ETF)
Daily SPY log returns, 1993-2026. Train 1993-2007 (choose BOCPD's expected regime length by model evidence; fit
GARCH(1,1)), validation 2008-2015 (reported, not used for choices), test 2016-01-01 to 2026-11-27 (used once).
Forecasters: BOCPD variance model, EWMA (lambda 0.94), rolling 21 and 63 days, GARCH(1,1).

* **H15** BOCPD's one-day-ahead QLIKE loss is lower than EWMA's on the test period (Diebold-Mariano, Newey-West
  5 lags, one-sided p < 0.05).
* **H16** Volatility targeting with BOCPD (weekly rebalancing, weight = min(12% / forecast vol, 1), 2 bp per unit
  of turnover, cash earns nothing) has a higher net Sharpe ratio than with EWMA on the test period (stationary block
  bootstrap, one-sided p < 0.05).
* Stated prior expectation: neither is likely to hold; EWMA is a strong baseline.

### R3 - Stock-bond correlation regimes
Weekly SPY returns against weekly changes in the 10-year Treasury yield, 2002-2026 (test 2016-2026).

* **H17** BOCPD's (Inverse-Wishart) one-week-ahead predictive log score is higher than that of a rolling 52-week
  Gaussian covariance on the test period (Diebold-Mariano, one-sided p < 0.05).
* Descriptive: dates of detected correlation regimes against sign changes of the 26-week rolling correlation.

## Multiple testing
H13-H17 are tested with p-values; they are reported raw and Holm-adjusted across the five. H1-H12 are criteria on
simulated data with known answers, reported as met or not met.

## Amendment 1 (2026-11-29, after a smoke test, before the full runs)

A smoke test of the experiment code (60 replications per cell, run only to find bugs) showed that BOCPD with the
alarm window fixed in the code, w = 10, detected only 80% of one-standard-deviation shifts within 400 observations,
while every other detector found about 100%. The reason is structural, not a bug: for a moderate shift the posterior
becomes confident only after 15-20 post-change points, by which time the new regime is older than the window, so
P(r_t < 10) never crosses the threshold.

Change: every synthetic experiment that includes BOCPD also runs a second configuration with a longer alarm window,
w = 50 (`bocpd_w50`, `bocpd_var_w50`, `bocpd_corr_w50`, `bocpd_beta_w50`), calibrated to the same ARL0. The
pre-registered configuration is kept, and H2, H3, H9, H10 and H11 are evaluated on it as registered. The w = 50
results are reported next to them and labelled **post hoc**; their hypothesis checks are exploratory.

Noted but not changed: the self-starting CUSUM restarts with a 50-observation warm-up after an alarm, as registered;
after a false alarm shortly before a change this delays detection.
