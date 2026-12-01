# Financial Time Machine - research report

*Generated 2026-12-01 from `results/` by `scripts/write_report.py`. Every number in the tables is read from the result files; the interpretation was written after reading them. Data classes: **synthetic** (simulated, known truth), **historical** (real data replayed point in time), **backtest** (historical simulation of a trading rule with costs). Nothing here is a live signal or investment advice.*

## Summary

**What was built.** CUSUM (with exact average run lengths), Page-Hinkley, the SPRT and Shiryaev-Roberts procedures, likelihood-ratio tests, Bayesian online change-point detection (BOCPD) with six conjugate models, PELT and related segmentation, Fearnhead's exact Bayesian segmentation and a hidden semi-Markov model, all from scratch and all verified: BOCPD and Fearnhead equal brute-force enumeration, the segmentations equal ruptures, Page-Hinkley equals river, the HSMM reduces exactly to hmmlearn's HMM, and the browser port equals the Python. A point-in-time data layer reads SEC filings with their filing dates, and a company monitor replays 130 series for ten companies, their industries and the markets.

**Simulated data (known truth, matched false-alarm rate).**

* Theory holds: built for the true one-standard-deviation shift, CUSUM and Shiryaev-Roberts detect fastest (8.6 and 7.3 observations); the best practical detector, a self-starting GLR that needs neither the pre-change parameters nor the shift size, needs 10.0.
* BOCPD as registered (alarm when a change within the last 10 observations becomes likely) was slow for moderate shifts (36.7 observations, 87% detected): the posterior becomes confident only once the new regime is older than the window. A 50-observation window, added post hoc and labelled as such, cut that to 12.1 with every change found, and gave the best online precision and recall with repeated changes (F1 0.92 against 0.54 for a two-window test).
* Heavy tails and autocorrelation destroy calibration: Student-t(3) noise cut BOCPD's ARL0 from 500 to 54, and AR(1) noise with phi 0.6 cut every detector's to 12-38. Prewhitening restored it (434 and 535).
* Simple baselines are hard to beat for correlation and beta breaks: two-window tests were faster than BOCPD in all four cases.
* The HSMM recovered regime durations (58 against a true 60; the HMM implied 45) but did not segment more accurately than an HMM.

**Real data, replayed at filing dates.**

* 70% of alerts classified as economically meaningful still held over the next four quarters (212 of 303), against 10% of statistical anomalies and a 53% base rate of material moves (p < 1e-8). Part of that is mechanical, and a naive rule (last two quarters against the previous eight) was right 63% of the time with 75% more flags (post hoc, p = 0.04): the change-point machinery buys fewer, somewhat more reliable alerts with dates, not new information.
* For S&P 500 volatility, BOCPD's forecasts were no better than EWMA (p = 0.62) and worse than GARCH. Volatility targeting with any forecaster had similar net Sharpe ratios (0.83-0.91 against 0.84 for buy-and-hold, 2016-2026), with no significant difference between forecasters. No trading edge is claimed.
* For the stock-bond correlation, BOCPD's density forecasts beat a rolling 52-week Gaussian (p = 0.008, 0.025 after Holm), and a post-hoc check attributes the gain to adapting to regimes rather than to fat tails.

## 1. What was built

* **Detectors, from scratch** (`src/ftm/detectors/`): CUSUM in log-likelihood-ratio, tabular and self-starting form with
  exact average run lengths (Brook-Evans), Siegmund's approximation and simulation; Page-Hinkley; Wald's SPRT with exact
  operating characteristics; Shiryaev-Roberts and Shiryaev's Bayesian procedure; likelihood-ratio tests (GLR profiles,
  CUSUM-KS, Chow, sup-F with simulated Andrews critical values, OLS-CUSUM, window-limited GLR); Bayesian online change-point
  detection with six conjugate models; optimal partitioning, PELT, binary segmentation and segment neighbourhood; Fearnhead's
  exact Bayesian segmentation; a Gaussian hidden semi-Markov model with censored forward-backward, EM and Viterbi.
* **Checks**: BOCPD and Fearnhead equal brute-force enumeration; PELT and friends equal ruptures; Page-Hinkley equals river;
  the HSMM with geometric durations equals hmmlearn's HMM; OLS-CUSUM equals statsmodels; CUSUM ARLs match published values;
  the browser engine matches Python on 34 golden checks.
* **Data, point in time**: SEC XBRL company facts with filing dates, derived quarters and tag splicing checks; dimensional XBRL
  for customer concentration; Census M3 and BLS producer prices; the Federal Reserve's credit spread; Treasury yields; market
  prices used only for derived statistics.
* **Company monitor**: process estimates, online detection replayed at filing dates, hindsight segmentation, alerts with
  magnitudes, intervals, before/after tests and evidence, and a classification into economically meaningful changes and
  statistical anomalies; a time-machine replay of what the hindsight view looked like at any past date.
* **Interface**: a static research terminal (monitor with time-machine slider, detector lab with CSV upload, streaming demo,
  experiments, interactive mathematics), a REST API and a command line.

## 2. Pre-registration scorecard

Hypotheses were fixed in `docs/PREREGISTRATION.md` (commit 8c7542f) before any experiment ran; Amendment 1 (commit b8b7c4a) added a post-hoc BOCPD configuration after a smoke test, before the full runs. Post-hoc rows are exploratory.

| Hypothesis | Experiment | Data | Result | Evidence |
|---|---|---|---|---|
| H1 | E2-matched-arl | synthetic | supported | oracle max 8.56 vs best non-oracle 9.96 (glr_selfstart) |
| H2 | E2-matched-arl | synthetic | not supported | BOCPD 36.68 vs oracle CUSUM 8.56 (ratio 4.28) |
| H2-post-hoc | E2-matched-arl | synthetic | not supported | BOCPD w=50 12.09 (detected 100%) vs oracle CUSUM 8.56; registered w=10: 36.68 (detected 87%) |
| H3 | E2-matched-arl | synthetic | not supported | d=0.5: rolling 183.1, two-window 128.1, BOCPD 99.7; d=0.75: rolling 159.5, two-window 72.4, BOCPD 60.5; d=1.0: rolling 142.2, two-window 29.8, BOCPD 36.7; d=1.5: rolling 117.1, two-window 8.6, BOCPD 7.6; d=2.0: rolling 95.8, two-window 6.8, BOCPD 2.6; d=3.0: rolling 25.2, two-window 6.0, BOCPD 1.0 |
| H3-post-hoc | E2-matched-arl | synthetic | supported | d=0.5: BOCPD w=50 58.1; d=0.75: BOCPD w=50 19.9; d=1.0: BOCPD w=50 12.1; d=1.5: BOCPD w=50 6.3; d=2.0: BOCPD w=50 4.3; d=3.0: BOCPD w=50 3.2 |
| H4 | E2-matched-arl | synthetic | supported | GLR 41.1 vs CUSUM 62.8 |
| H5 | E3-E4-robustness | synthetic | supported | bocpd/t3: 54; cusum_selfstart/t3: 168; bocpd/outliers_1pct: 75; cusum_selfstart/outliers_1pct: 177 |
| H6 | E3-E4-robustness | synthetic | not supported | bocpd_huber/t3: 384; cusum_selfstart_huber/t3: 348; bocpd_huber/outliers_1pct: 341; cusum_selfstart_huber/outliers_1pct: 430; Gaussian delay bocpd: 43.7 vs 24.0 clipped, cusum_selfstart: 12.6 vs 18.3 clipped |
| H7 | E3-E4-robustness | synthetic | supported | bocpd: 25; cusum_selfstart: 36; glr_selfstart: 38; two_window_mean: 27; page_hinkley: 30; bocpd_w50: 12; bocpd_prewhiten: 434; cusum_selfstart_prewhiten: 535 |
| H8 | E5-multiple-changes | synthetic | supported | PELT 0.905, Fearnhead 0.880, BinSeg 0.859 |
| H9 | E5-multiple-changes | synthetic | supported | BOCPD 0.805 vs two-window 0.541 |
| H9-post-hoc | E5-multiple-changes | synthetic | supported | BOCPD w=50 0.920 vs two-window 0.541 |
| H10 | E6-volatility | synthetic | not supported | ratio 0.5: BOCPD 126.1 (detected 44%) vs two-window 60.3; ratio 2.0: BOCPD 106.1 (detected 90%) vs two-window 96.2; ratio 4.0: BOCPD 32.8 (detected 100%) vs two-window 16.1 |
| H10-post-hoc | E6-volatility | synthetic | supported | ratio 0.5: BOCPD w=50 46.5 (detected 85%); ratio 2.0: BOCPD w=50 61.0 (detected 85%); ratio 4.0: BOCPD w=50 13.0 (detected 99%) |
| H11 | E7-correlation-beta | synthetic | not supported | {'rho0': 0.2, 'rho1': 0.7}: BOCPD 92.5 vs two-window 30.7; {'rho0': 0.6, 'rho1': 0.0}: BOCPD 57.7 vs two-window 26.7; {'b0': 1.0, 'b1': 1.5}: BOCPD 99.9 vs two-window 54.8; {'b0': 1.0, 'b1': 0.5}: BOCPD 93.7 vs two-window 46.9 |
| H11-post-hoc | E7-correlation-beta | synthetic | not supported | {'rho0': 0.2, 'rho1': 0.7}: BOCPD w=50 32.8; {'rho0': 0.6, 'rho1': 0.0}: BOCPD w=50 29.1; {'b0': 1.0, 'b1': 1.5}: BOCPD w=50 75.4; {'b0': 1.0, 'b1': 0.5}: BOCPD w=50 66.5 |
| H12 | E8-hsmm-vs-hmm | synthetic | not supported | wins 12/20; mean F1 HSMM 0.773 vs HMM 0.840; mean LL/obs -1.4700 vs -1.4765; true mean duration 60, HSMM 58.3, HMM implied 45.2 |
| H13 | R1-fundamental-alerts | historical | supported | meaningful 212/303 = 0.70 (95% CI 0.65-0.75); anomaly 5/50 = 0.10; p = 0.0000 |
| H14 | R1-fundamental-alerts | historical | supported | 212/303 = 0.70 vs base rate 0.53 (two-sided material moves, 3099 company-quarters); binomial p = 2.772e-09 |
| H15 | R2-spy-volatility | backtest | not supported | QLIKE BOCPD -8.3780 vs EWMA -8.3823; DM t = 0.31, p = 0.622; hazard chosen on 1993-2007: 1/100.0 |
| H16 | R2-spy-volatility | backtest | not supported | net Sharpe BOCPD 0.911 vs EWMA 0.865 (buy and hold 0.836); difference +0.046, bootstrap p = 0.102 |
| H17 | R3-stock-bond-correlation | historical | supported | mean log score BOCPD -3.4570 vs rolling -3.6430 (EWMA -3.5461); DM t = 2.40, p = 0.0082 |

Real-data p-values, raw and Holm-adjusted across the five registered tests:

| Hypothesis | p (raw) | p (Holm, 5 tests) |
|---|---|---|
| H13 | 4.3e-16 | 2.2e-15 |
| H14 | 2.8e-09 | 1.1e-08 |
| H15 | 0.62 | 0.62 |
| H16 | 0.1 | 0.2 |
| H17 | 0.0082 | 0.025 |

## 3. Synthetic experiments (known truth)

### E2 - detection delay at a matched false-alarm rate

Mean steady-state detection delay in observations (share of changes detected within 400 observations), change at t = 250, ARL0 = 500 for every detector (thresholds calibrated on separate simulated paths; the last column is the ARL0 measured on fresh paths).

| Detector | delta 0.25 | delta 0.5 | delta 0.75 | delta 1 | delta 1.5 | delta 2 | delta 3 | ARL0 on fresh paths |
|---|---|---|---|---|---|---|---|---|
| CUSUM, oracle | 117.0 (93%) | 38.4 (100%) | 15.6 (100%) | 8.6 (100%) | 4.5 (100%) | 2.7 (100%) | 1.4 (100%) | 525 |
| Shiryaev-Roberts, oracle | 84.4 (99%) | 27.4 (100%) | 13.2 (100%) | 7.3 (100%) | 3.9 (100%) | 2.4 (100%) | 1.3 (100%) | 526 |
| GLR, self-starting | 106.5 (86%) | 41.1 (100%) | 17.2 (100%) | 10.0 (100%) | 4.7 (100%) | 2.4 (100%) | 0.9 (100%) | 493 |
| CUSUM, self-starting | 122.7 (74%) | 62.8 (94%) | 22.3 (97%) | 11.8 (98%) | 10.4 (99%) | 7.3 (99%) | 5.5 (99%) | 498 |
| Page-Hinkley | 96.3 (82%) | 34.6 (98%) | 19.6 (100%) | 11.7 (98%) | 8.6 (100%) | 5.7 (100%) | 3.8 (100%) | 484 |
| BOCPD (w = 10, registered) | 135.4 (63%) | 99.7 (73%) | 60.5 (82%) | 36.7 (87%) | 7.6 (98%) | 2.6 (100%) | 1.0 (100%) | 446 |
| BOCPD (w = 50, post hoc) | 120.9 (70%) | 58.1 (89%) | 19.9 (99%) | 12.1 (100%) | 6.3 (100%) | 4.3 (100%) | 3.2 (100%) | 533 |
| Two-window t-test | 155.7 (57%) | 128.1 (71%) | 72.4 (78%) | 29.8 (90%) | 8.6 (99%) | 6.8 (100%) | 6.0 (100%) | 487 |
| Rolling z-score | 168.4 (61%) | 183.1 (59%) | 159.5 (62%) | 142.2 (62%) | 117.1 (65%) | 95.8 (73%) | 25.2 (84%) | 457 |

![E2 delays](figures/report_e2_delays.png)

Theory checks out (H1): built for the true one-standard-deviation shift, the oracle CUSUM (8.6) and Shiryaev-Roberts (7.3) are the fastest, and the self-starting GLR (10.0) comes closest among detectors that know nothing in advance. At half a standard deviation the GLR beats the self-starting CUSUM tuned for one (41.1 against 62.8, H4): with reference value k = 0.5 the CUSUM's drift at that shift is zero. Shiryaev-Roberts and Page-Hinkley were the best at the smallest shifts.

The registered BOCPD was slow and incomplete for moderate shifts (36.7 observations at one standard deviation, 87% detected; H2 and H3 not supported) yet the fastest of all for large ones (1.0 at three). Its alarm asks whether the current regime is younger than 10 observations; for a moderate shift the posterior becomes sure of the change only after 15-20 points, when the regime is already too old to count. The post-hoc 50-observation window gives up a little on large shifts (3.2) for much faster detection of moderate ones (12.1, all detected). Self-starting procedures rebuild their baseline after every alarm; a false alarm shortly before the change leaves too little clean data, which is why the self-starting CUSUM is slow even for large shifts (5.5 at three). Thresholds calibrated on one set of simulated paths held on fresh ones (ARL0 between 446 and 533).

### E1 - operating characteristics

E1 traces the trade-off behind E2: raising a threshold buys a longer ARL0 at the price of a longer delay. Over ARL0 values from about 500 to 2,000 the ranking at each shift size is the same as in E2 (beyond 2,000 the curves are unreliable: the 3,000-observation null paths censor the ARL0, and the delay, averaged over detected changes only, reflects the easy cases) (at one standard deviation and ARL0 1,000: GLR, Page-Hinkley and the self-starting CUSUM 13.3-13.6, BOCPD with w = 50 15.2, the two-window test 34.1, the registered BOCPD 53.0). The curves are in `results/experiments/E1-operating-curves/curves.csv` and drive the threshold controls in the terminal.

### E3/E4 - heavy tails, outliers, autocorrelation, volatility clustering

ARL0 (mean observations to the first false alarm; nominal 500) when the noise departs from the i.i.d. Gaussian assumption under which every threshold was calibrated:

| Detector (ARL0, nominal 500) | gaussian | t5 | t3 | outliers_1pct | ar_0.3 | ar_0.6 | garch |
|---|---|---|---|---|---|---|---|
| BOCPD (w = 10, registered) | 467 | 119 | 54 | 75 | 86 | 25 | 235 |
| BOCPD (w = 50, post hoc) | 499 | 114 | 48 | 56 | 82 | 12 | 133 |
| CUSUM, self-starting | 514 | 276 | 168 | 177 | 99 | 36 | 275 |
| GLR, self-starting | 409 | 109 | 72 | 89 | 118 | 38 | 265 |
| Page-Hinkley | 469 | 522 | 431 | 172 | 92 | 30 | 383 |
| Two-window t-test | 531 | 642 | 897 | 617 | 107 | 27 | 466 |
| BOCPD + Huber clip | 500 | 387 | 384 | 341 | 81 | 22 | 240 |
| CUSUM self-start + Huber | 437 | 355 | 348 | 430 | 92 | 36 | 248 |
| BOCPD + prewhitening | 597 | 59 | 11 | 32 | 546 | 434 | 203 |
| CUSUM self-start + prewhitening | 633 | 280 | 123 | 112 | 588 | 535 | 226 |

Mean delay for a one-standard-deviation shift under the same noise:

| Detector (mean delay, 1-sd shift) | gaussian | t3 | outliers_1pct | ar_0.6 |
|---|---|---|---|---|
| BOCPD (w = 10, registered) | 43.7 | 26.6 | 38.5 | 13.6 |
| BOCPD + Huber clip | 24.0 | 17.0 | 39.7 | 13.4 |
| BOCPD + prewhitening | 31.5 | 20.8 | 44.9 | 71.2 |
| BOCPD (w = 50, post hoc) | 12.4 | 17.9 | 19.3 | 21.1 |
| CUSUM, self-starting | 12.6 | 31.6 | 49.0 | 35.0 |
| CUSUM self-start + Huber | 18.3 | 10.8 | 17.9 | 29.6 |
| CUSUM self-start + prewhitening | 12.2 | 33.1 | 50.5 | 55.9 |
| GLR, self-starting | 10.3 | 10.3 | 12.9 | 10.5 |
| Page-Hinkley | 11.3 | 12.0 | 16.7 | 28.5 |
| Two-window t-test | 32.7 | 14.2 | 44.5 | 14.9 |

![E3/E4](figures/report_e34_arl.png)

Calibrated on Gaussian noise, the Gaussian-likelihood detectors fire far too often when tails are heavy: BOCPD's ARL0 fell to 54 under Student-t(3) noise and to 75 with 1% outliers (H5). The two-window test, which averages ten points, barely noticed, and Page-Hinkley was hurt mainly by outliers. Huber clipping around a rolling median, recalibrated on Gaussian noise, restored ARL0 to 341-430, but slowed the self-starting CUSUM by 45% on clean data, beyond the registered 25% (H6 not supported; the clipped BOCPD happened to be faster than the plain one). Autocorrelation is worse: AR(1) noise with phi 0.6 cut every detector's ARL0 to 12-38 (H7), and prewhitening with phi estimated on the first 100 observations restored it (434 and 535) at a price - a mean shift in the data is a smaller shift in the residuals, and prewhitened BOCPD found only 70% of one-standard-deviation shifts in that setting. Volatility clustering (GARCH) roughly halved the ARL0 of the likelihood-based detectors. BOCPD is also sensitive to its hazard and prior when the threshold is held fixed: an expected regime length of 25 instead of 250 meant a false alarm every 23 observations, while 1,000 or 5,000 detected only 59% and 40% of shifts. Thresholds have to be recalibrated whenever these settings change.

BOCPD prior sensitivity (threshold fixed at the calibrated setting, expected regime length 250):

| setting | arl0_mean | sadd_mean_delta1 | detected_delta1 |
|---|---|---|---|
| lambda_25 | 23 | 7.0 | 100% |
| lambda_100 | 159 | 19.6 | 98% |
| lambda_250 | 506 | 36.7 | 86% |
| lambda_1000 | 1638 | 34.4 | 58% |
| lambda_5000 | 2365 | 35.9 | 40% |
| prior_scale_0.25 | 209 | 66.2 | 94% |
| prior_scale_4 | 1893 | 45.6 | 24% |

### E5 - multiple change points: precision and recall

F1 by noise type (online: an alarm within 60 points of a change counts; offline: within 5 points), 200 series of 1,000 points with regimes of mean length 120:

| mode | method | gaussian | t3 | ar_0.5 | precision (Gaussian) | recall (Gaussian) |
|---|---|---|---|---|---|---|
| offline | Binary segmentation (BIC) | 0.859 | 0.841 | 0.459 | 0.869 | 0.855 |
| offline | Fearnhead MAP | 0.88 | 0.631 | 0.589 | 0.896 | 0.87 |
| offline | Fearnhead, P(change) > 0.5 | 0.6 | 0.587 | 0.523 | 0.95 | 0.459 |
| offline | PELT (BIC penalty) | 0.905 | 0.775 | 0.321 | 0.911 | 0.9 |
| online | BOCPD (w = 10, registered) | 0.805 | 0.535 | 0.481 | 0.808 | 0.825 |
| online | BOCPD (w = 50, post hoc) | 0.92 | 0.695 | 0.628 | 0.881 | 0.974 |
| online | CUSUM, self-starting | 0.817 | 0.696 | 0.521 | 0.756 | 0.916 |
| online | GLR, self-starting | 0.152 | 0.154 | 0.145 | 0.085 | 0.819 |
| online | Two-window t-test | 0.541 | 0.529 | 0.363 | 0.387 | 0.93 |

With repeated changes the exact offline methods are accurate under Gaussian noise (PELT F1 0.905, Fearnhead MAP 0.880; binary segmentation 0.859, within 0.05 of PELT; H8). BOCPD was the best registered online detector (F1 0.805 against 0.541 for the two-window test, H9), and the post-hoc w = 50 version reached 0.920; the online and offline scores are not directly comparable, since online F1 accepts an alarm within 60 points and offline F1 needs the location within 5. Heavy tails hurt the Gaussian-cost methods most (PELT precision 0.68, Fearnhead MAP F1 0.631); binary segmentation, which splits only where the gain is large, degraded least (0.841). Autocorrelated noise breaks every method: PELT's F1 fell to 0.321 with a precision of 0.204, because every slow wander gets its own segment. The self-starting GLR scored 0.15: its scores were computed once over the whole series, so after the first change the baseline mixes regimes and it alarms continuously (73 false alarms per 1,000 points). That is a flaw of this configuration, kept as a warning: a self-starting statistic must rebuild its baseline after every change, as the self-starting CUSUM does (F1 0.817).

### E6 - volatility changes

Mean delay (share detected) by variance ratio:

| Detector | variance x0.5 | variance x2 | variance x4 |
|---|---|---|---|
| BOCPD variance (w = 10) | 126.1 (44%) | 106.1 (90%) | 32.8 (100%) |
| BOCPD variance (w = 50, post hoc) | 46.5 (85%) | 61.0 (85%) | 13.0 (99%) |
| CUSUM on log squares | 126.6 (78%) | 158.5 (41%) | 46.8 (87%) |
| Two-window variance ratio | 60.3 (84%) | 96.2 (71%) | 16.1 (100%) |

False alarms when volatility clusters (GARCH(1,1), no regime change), ARL0:

| Detector | arl0_mean | arl0_median |
|---|---|---|
| BOCPD variance (w = 10) | 190 | 135 |
| CUSUM on log squares | 237 | 163 |
| Two-window variance ratio | 89 | 63 |

For volatility changes the registered BOCPD (w = 10) lost to the two-window variance ratio at every ratio and found only 44% of halvings of the variance (H10 not supported): variance evidence accumulates slowly, as with moderate mean shifts. With w = 50 (post hoc) BOCPD was the fastest at every ratio (46.5, 61.0 and 13.0 observations against 60.3, 96.2 and 16.1). The CUSUM on log squared values was the slowest for increases. Under GARCH noise without any regime change all three fired too often (ARL0 89-237): volatility clustering looks like a sequence of regimes, which is also what the real S&P 500 series shows.

### E7 - correlation and relationship breaks

| Detector | beta 1 -> 0.5 | beta 1 -> 1.5 | correlation 0.2 -> 0.7 | correlation 0.6 -> 0 |
|---|---|---|---|---|
| BOCPD Inverse-Wishart (w = 20) |  |  | 92.5 (69%) | 57.7 (80%) |
| BOCPD Inverse-Wishart (w = 50, post hoc) |  |  | 32.8 (96%) | 29.1 (93%) |
| BOCPD regression (w = 20) | 93.7 (73%) | 99.9 (78%) |  |  |
| BOCPD regression (w = 50, post hoc) | 66.5 (76%) | 75.4 (79%) |  |  |
| Two-window beta | 46.9 (88%) | 54.8 (92%) |  |  |
| Two-window correlation |  |  | 30.7 (98%) | 26.7 (98%) |

Correlation and beta breaks are where the simplest method wins. The two-window tests detected a correlation jump from 0.2 to 0.7 in 30.7 observations and a beta change from 1.0 to 1.5 in 54.8, against 92.5 and 99.9 for the registered BOCPD. With w = 50 BOCPD came close on correlations (32.8 and 29.1 against 30.7 and 26.7) but stayed slower on betas (H11 not supported in either form). A plausible reason: the Inverse-Wishart and regression models spend evidence on parameters that did not change (both variances, the intercept and the noise variance), while each two-window statistic tests only the parameter that did.

### E8 - hidden semi-Markov versus hidden Markov

| Model | test log-lik / obs | boundary F1 | state accuracy | mean duration (true 60) |
|---|---|---|---|---|
| HSMM (nonparametric durations) | -1.4700 | 0.773 | 0.941 | 58.3 |
| HMM (geometric durations) | -1.4765 | 0.840 | 0.941 | 45.2 |

The hidden semi-Markov model recovered the duration distribution (estimated mean duration 58.3 against the true 60; the HMM's geometric durations implied 45.2) and had the higher average out-of-sample likelihood (-1.4700 against -1.4765 per observation), but it won only 12 of 20 pairs, short of the registered 15, and its Viterbi boundaries were less accurate (F1 0.773 against 0.840; H12 not supported). The HMM's average is pulled down by one pair where its EM converged to a poor solution (F1 0, state accuracy 51%); the HSMM never failed that way but placed more boundaries than there were changes (34.3 against 32.8).

## 4. Real data

### Company monitors

130 series were replayed at their publication dates: eight SEC fundamentals per company where tagged, customer concentration (AAOI, LITE), Census and BLS industry series, weekly volatility, volume, correlation and beta for every stock, credit spreads and the stock-bond correlation. Alerts by family and label:

| family | economically_meaningful | statistical_anomaly | pending |
|---|---|---|---|
| credit | 13 | 9 | 0 |
| customers | 2 | 5 | 1 |
| fundamentals | 320 | 52 | 2 |
| market | 535 | 151 | 9 |
| orders | 48 | 7 | 0 |
| pricing | 15 | 36 | 0 |
| shipments | 11 | 6 | 0 |

Across the 126 series with enough data (four were too short), the monitor raised 1,222 alerts: 944 classified as economically meaningful, 266 as statistical anomalies and 12 still pending. Most (695) are in the weekly market series, where 11 to 36 years of weekly data and modest materiality thresholds (a 30% change in volatility, 0.2 in correlation) qualify many shifts; 374 are on company fundamentals. On the fundamentals, the online detector found 78-91% of the changes that the hindsight segmentation finds with all the data, with a median delay of zero to one quarter after the change (two for backlog growth) - that is, at the filing of the first or second quarter of the new regime.

![NVIDIA revenue growth](figures/report_case_nvda_revenue.png)

NVIDIA. The 2023 data-centre break was flagged with the filing of the July 2023 quarter (filed 28 August 2023) as a +165-point change in revenue growth; the 2019 crypto hangover (-72.5 points, filed February 2019) and the 2022 slowdown (-67 points, filed August 2022) were each flagged at their first filings. The hindsight regimes agree on the dates.

![Intel gross margin](figures/report_case_intc_gm.png)

Intel's gross margin fell in steps, with meaningful alerts in 2020 (-8.0 points), 2022 (-14.9) and 2024 (-12.1). The 2024 alert was decided on two quarters, one of them hit by impairment charges (15.0%), so the robustness check had little to work with; the next four quarters still averaged 34.7% against 39.2% before, so R1 counts it as confirmed.

![NVIDIA gross margin (masking)](figures/report_case_nvda_gm.png)

NVIDIA's gross margin shows what outliers do to detection. The 43.5% quarter in mid-2022 (inventory charges) and the recovery quarters after it widened the regime's estimated variance, so the rise to 70-78% that the hindsight segmentation dates to July 2023 was flagged only with the filing of the April 2024 quarter (29 May 2024), about three quarters late; the self-starting CUSUM did not flag it at all. The 2022 alert itself was classified as meaningful when decided and reverted within a quarter.

![Celsius revenue growth](figures/report_case_celh_revenue.png)

Celsius. Growth slowed from about 96% to 30% in early 2024 (flagged at the filing of the March 2024 quarter) and turned negative later in 2024. The re-acceleration to +84% and +173% in mid-2025, consistent with consolidating the acquired Alani Nu business, was flagged only in May 2026: after an alarm the rule waits four quarters before it can fire again, and the previous alarm came in May 2025. A refractory period that suits stable series delays the second of two quick changes.

![AAOI customer concentration](figures/report_case_aaoi_customers.png)

Applied Optoelectronics' largest customer took 52-55% of revenue in 2015-16 (Amazon), 26% in 2021 (ATX Networks led) and 53% in 2025 (Digicomm), each figure from the 10-K with its accession number. With one observation a year the monitor raised two alerts, both statistical anomalies (too small or too brief): eleven annual points are too few for confident detection, whatever the method.

![Credit spreads](figures/report_case_gz.png)

Corporate credit spreads (Gilchrist-Zakrajsek, Federal Reserve). The detected regimes line up with known stress episodes - 1974-75, 1986, 1998, 2002, 2008 (+3.6 points; flagged at the assumed publication date in January 2009), the 2009 recovery, and the 2020 shock and recovery.

![S&P 500 volatility regimes](figures/report_case_spy_vol.png)

S&P 500 volatility regimes (weekly realised variance, a derived statistic). Flagged increases include August 2007, the 2008 crisis (+2.15 in log variance: volatility roughly tripled), 2010, 2011, late 2015, early 2018, March 2020 (+3.54: about six-fold) and the April 2025 sell-off, with the calm regimes in between.

Economically meaningful alerts on fundamentals, orders and customer concentration raised since January 2025 (dates are when the alarm and the classification became possible):

| entity | metric | change_date | alarm_known_at | decision_known_at | title |
|---|---|---|---|---|---|
| AAOI | cfo_to_revenue | 2026-06-30 | 2026-11-05 | 2026-11-05 | Cash conversion changed: improved +45.9pp (from -43.4 to 2.5) |
| CAT | rpo_yoy | 2025-12-31 | 2026-11-04 | 2026-11-04 | Order growth changed: improved +63.9pp (from 49.1 to 113.1) |
| COHR | revenue_yoy | 2026-06-30 | 2026-11-04 | 2026-11-04 | Revenue growth changed: improved +20.3pp (from 21.5 to 41.8) |
| LITE | cash_conversion_cycle | 2026-06-27 | 2026-11-03 | 2026-11-03 | Cash conversion changed: improved -54.8 days (from 74.8 to 20.0) |
| INTC | revenue_yoy | 2026-06-27 | 2026-10-30 | 2026-10-30 | Revenue growth changed: improved +22.2pp (from 0.9 to 23.2) |
| INTC | operating_margin | 2026-06-27 | 2026-10-30 | 2026-10-30 | Operating margin changed: improved +24.5pp (from -11.3 to 13.2) |
| COHR | gross_margin | 2025-09-30 | 2026-08-14 | 2026-08-14 | Gross margin changed: improved +2.3pp (from 35.1 to 37.4) |
| NVDA | inventory_days | 2025-07-27 | 2026-05-20 | 2026-05-20 | Inventory days changed: deteriorated +54.1 days (from 59.3 to 113.4) |
| CELH | revenue_yoy | 2025-06-30 | 2026-05-07 | 2026-05-07 | Revenue growth changed: improved +142.2pp (from -14.2 to 127.9) |
| COHR | capex_to_revenue | 2026-03-31 | 2026-05-06 | 2026-08-14 | Capital intensity changed: shifted +14.0pp (from 7.6 to 21.6) |
| COHR | inventory_days | 2025-12-31 | 2026-05-06 | 2026-05-06 | Inventory days changed: deteriorated +22.3 days (from 142.7 to 165.0) |
| LITE | cfo_to_revenue | 2025-12-27 | 2026-05-06 | 2026-05-06 | Cash conversion changed: improved +15.2pp (from 6.9 to 22.1) |
| INTC | cash_conversion_cycle | 2026-03-28 | 2026-04-24 | 2026-07-24 | Cash conversion changed: deteriorated +39.3 days (from 32.5 to 71.8) |
| NFLX | cfo_to_revenue | 2026-03-31 | 2026-04-17 | 2026-07-17 | Cash conversion changed: improved +7.5pp (from 21.0 to 28.5) |
| FTAI | revenue_yoy | 2023-09-30 | 2026-02-27 | 2026-02-27 | Revenue growth changed: deteriorated -145.8pp (from 163.1 to 17.3) |
| AAOI | revenue_yoy | 2025-12-31 | 2026-02-26 | 2026-05-07 | Revenue growth changed: deteriorated -65.2pp (from 107.8 to 42.6) |
| AAOI | capex_to_revenue | 2025-09-30 | 2026-02-26 | 2026-02-26 | Capital intensity changed: shifted +22.0pp (from 27.2 to 49.1) |
| AAOI | inventory_days | 2025-06-30 | 2026-02-26 | 2026-02-26 | Inventory days changed: deteriorated +58.5 days (from 122.2 to 180.6) |
| CAT | revenue_yoy | 2025-09-30 | 2026-02-13 | 2026-02-13 | Revenue growth changed: improved +16.7pp (from -3.0 to 13.8) |
| CAT | gross_margin | 2025-12-31 | 2026-02-13 | 2026-05-06 | Gross margin changed: deteriorated -3.8pp (from 36.6 to 32.8) |
| COHR | cfo_to_revenue | 2025-09-30 | 2026-02-04 | 2026-02-04 | Cash conversion changed: deteriorated -9.4pp (from 12.6 to 3.2) |
| LITE | revenue_yoy | 2025-06-28 | 2026-02-04 | 2026-02-04 | Revenue growth changed: improved +49.4pp (from 10.6 to 59.9) |
| FRED:ANAPNO | industry_orders_yoy | 2025-01-01 | 2026-01-04 | 2026-01-04 | Order growth changed: improved +150.3pp (from -15.5 to 134.8) |
| NVDA | revenue_yoy | 2025-01-26 | 2025-11-19 | 2025-11-19 | Revenue growth changed: deteriorated -41.7pp (from 108.0 to 66.3) |
| NVDA | cash_conversion_cycle | 2025-10-26 | 2025-11-19 | 2026-02-25 | Cash conversion changed: deteriorated +37.4 days (from 79.4 to 116.8) |

### R1 - do economically meaningful alerts persist?

| Alert label | evaluable | confirmed | rate | 95% interval |
|---|---|---|---|---|
| economically_meaningful | 303 | 212 | 0.70 | 0.65-0.75 |
| statistical_anomaly | 50 | 5 | 0.10 | 0.04-0.21 |

Unconditional rate of material moves (two-sided, all company-quarters): 0.53.

![R1](figures/report_r1_confirmation.png)

By metric:

| metric | label | n | confirmed |
|---|---|---|---|
| capex_to_revenue | economically_meaningful | 33 | 0.76 |
| capex_to_revenue | statistical_anomaly | 15 | 0.00 |
| cash_conversion_cycle | economically_meaningful | 41 | 0.66 |
| cash_conversion_cycle | statistical_anomaly | 4 | 0.00 |
| cfo_to_revenue | economically_meaningful | 31 | 0.74 |
| gross_margin | economically_meaningful | 50 | 0.74 |
| gross_margin | statistical_anomaly | 4 | 0.25 |
| inventory_days | economically_meaningful | 31 | 0.81 |
| inventory_days | statistical_anomaly | 14 | 0.07 |
| operating_margin | economically_meaningful | 50 | 0.64 |
| operating_margin | statistical_anomaly | 2 | 0.50 |
| revenue_yoy | economically_meaningful | 60 | 0.62 |
| revenue_yoy | statistical_anomaly | 11 | 0.18 |
| rpo_yoy | economically_meaningful | 7 | 0.86 |

Online detection against the hindsight segmentation (Fearnhead MAP with all data):

| metric | hindsight_changes | detected_share | median_delay | mean_delay |
|---|---|---|---|---|
| capex_to_revenue | 42 | 0.81 | 1.0 | 0.9 |
| cash_conversion_cycle | 34 | 0.91 | 1.0 | 0.8 |
| cfo_to_revenue | 19 | 0.79 | 0.0 | 0.5 |
| gross_margin | 52 | 0.81 | 0.0 | 0.5 |
| inventory_days | 43 | 0.88 | 0.5 | 0.7 |
| operating_margin | 40 | 0.78 | 1.0 | 0.7 |
| revenue_yoy | 71 | 0.80 | 1.0 | 1.0 |
| rpo_yoy | 9 | 0.78 | 2.0 | 1.4 |

212 of 303 economically meaningful alerts on fundamentals were confirmed by the next four quarters (70%; 95% interval 65-75%), against 5 of 50 statistical anomalies (10%) and an unconditional 53% rate of material moves (H13 and H14, p < 1e-8, robust to Holm). Two caveats matter more than the p-values. First, part of the separation is mechanical: classification and confirmation use the same materiality threshold and fundamentals are persistent, so a large recent move tends to stay large. Second, a naive rule without any change-point model, checked post hoc (X1 below), did nearly as well. Confirmation rates were similar across metrics (62-81% for those with at least 30 alerts; revenue growth lowest) and companies (59-78%). These figures come from a re-run after fixing a data bug found while building the terminal: two early XBRL quarters were dated a day apart in different filings (Caterpillar 2011, NVIDIA 2010) and had become duplicate observations; the first run gave 211 of 304 and 4 of 55, with the same conclusions.

**X1 (post hoc): a naive rule as the baseline.** Flag a quarter when the mean of the last two quarters is at least the materiality threshold away from the mean of the eight before them (no further flags for four quarters), and score it exactly like R1:

| rule | flags | confirmed | rate | ci_lo | ci_hi |
|---|---|---|---|---|---|
| monitor: economically meaningful alerts | 303 | 212 | 0.700 | 0.646 | 0.749 |
| naive: last 2 quarters vs previous 8, materiality | 531 | 334 | 0.629 | 0.587 | 0.669 |

The monitor's meaningful alerts were confirmed somewhat more often (70% against 63%, two-sided Fisher p = 0.04) and were 43% fewer. The change-point machinery buys fewer, somewhat more reliable alerts with an estimated date, an interval and evidence attached; it does not extract information that the reported numbers do not contain.

### R2 - volatility regimes in a systematic setting (SPY, backtest)

One-day-ahead variance forecasts, mean QLIKE loss (lower is better):

| forecaster | train | validation | test |
|---|---|---|---|
| bocpd | -8.3135 | -8.0725 | -8.3780 |
| ewma_0.94 | -8.3442 | -8.1066 | -8.3823 |
| garch_11 | -8.3601 | -8.1248 | -8.4197 |
| rolling_21 | -8.3096 | -8.0455 | -8.3197 |
| rolling_63 | -8.3122 | -8.0074 | -8.2528 |

Diebold-Mariano tests on the test period (negative mean difference = BOCPD better):

| comparison | mean_diff | t | p_less | n |
|---|---|---|---|---|
| bocpd - ewma | 0.00431 | 0.31 | 0.622 | 2742 |
| bocpd - rolling_21 | -0.05832 | -3.00 | 0.001 | 2742 |
| bocpd - rolling_63 | -0.12529 | -2.80 | 0.003 | 2742 |
| bocpd - garch_11 | 0.04168 | 2.38 | 0.991 | 2742 |

Volatility targeting (weekly rebalancing, weight = min(12% / forecast, 1), 2 bp per unit of turnover, cash earns nothing):

| strategy | period | ann_return | ann_vol | sharpe | max_drawdown | avg_weight | turnover_per_year |
|---|---|---|---|---|---|---|---|
| buy_and_hold | validation | 8.71% | 22.14% | 0.394 | -51.9% | 1.00 | 0.0 |
| buy_and_hold | test | 14.89% | 17.81% | 0.836 | -33.7% | 1.00 | 0.0 |
| bocpd | validation | 7.23% | 12.07% | 0.599 | -23.2% | 0.77 | 2.3 |
| bocpd | test | 10.57% | 11.60% | 0.911 | -16.7% | 0.83 | 2.2 |
| ewma_0.94 | validation | 7.00% | 11.95% | 0.586 | -23.6% | 0.76 | 2.0 |
| ewma_0.94 | test | 10.07% | 11.64% | 0.865 | -17.4% | 0.82 | 2.0 |
| rolling_21 | validation | 6.65% | 12.11% | 0.549 | -25.3% | 0.77 | 2.3 |
| rolling_21 | test | 10.62% | 11.71% | 0.907 | -16.2% | 0.83 | 2.2 |
| rolling_63 | validation | 7.08% | 12.40% | 0.571 | -23.3% | 0.76 | 1.0 |
| rolling_63 | test | 10.17% | 12.32% | 0.825 | -20.6% | 0.82 | 1.1 |
| garch_11 | validation | 6.95% | 11.96% | 0.581 | -24.4% | 0.76 | 2.3 |
| garch_11 | test | 10.10% | 11.55% | 0.875 | -17.3% | 0.82 | 2.2 |

With the hazard chosen on 1993-2007 by model evidence (expected regime length 100 days), BOCPD's one-day variance forecasts were indistinguishable from EWMA's in 2016-2026 (QLIKE -8.378 against -8.382; Diebold-Mariano p = 0.62; H15 not supported), better than rolling 21- and 63-day windows, and worse than a GARCH(1,1) fitted on 1993-2007, which was the best forecaster in every period. Volatility targeting raised the net Sharpe ratio above buy-and-hold for every forecaster except the 63-day window (0.83-0.91 against 0.84) and cut the maximum drawdown from 34% to 16-21%, but the forecasters were indistinguishable from each other: BOCPD's 0.911 against EWMA's 0.865 has a bootstrap p-value of 0.10 (H16 not supported). This is a backtest without leverage or interest on cash, and it is not evidence of an edge.

### R3 - stock-bond correlation regimes

| model | mean_log_score |
|---|---|
| bocpd_inverse_wishart | -3.4570 |
| rolling_52w_gaussian | -3.6430 |
| ewma_0.97_gaussian | -3.5461 |

![Stock-bond correlation](figures/report_stock_bond_corr.png)

BOCPD with an Inverse-Wishart model gave better one-week-ahead density forecasts of S&P 500 returns and 10-year yield changes than a rolling 52-week Gaussian covariance (mean log score -3.457 against -3.643 per week; Diebold-Mariano p = 0.008, 0.025 after Holm; H17 supported) and than an EWMA covariance (p = 0.043, not registered). Post-hoc check X2 asks whether the gain is just the Student-t's fatter tails: the same model forced into a single regime scored -3.561 (BOCPD better, p = 0.002) and a rolling 52-week Student-t -3.579 (p = 0.013), so most of the gain comes from adapting to regimes.

The posterior correlation between weekly stock returns and yield changes was positive (about +0.3 to +0.5; bonds hedged equities) until early 2021, near zero through 2021-22, and negative from late 2022 to early 2025 (-0.2 to -0.45: stocks fell when yields rose, so bonds no longer hedged), followed by a brief positive swing in spring 2025. Discrete alarms fired in May 2021, March 2022, May 2023, April 2025 and October 2025; the slow slide into the negative regime during 2022 raised no alarm of its own, but the posterior followed it.

X2 (post hoc), test-period mean log scores:

| model | mean_log_score_test |
|---|---|
| bocpd_hazard_1_104 | -3.4570 |
| one_regime_hazard_1e-7 | -3.5612 |
| rolling_52w_student_t | -3.5788 |

## 5. Failed experiments, negative results and surprises

* **The registered BOCPD alarm rule** (a change within the last 10 observations) was too short-sighted for moderate shifts, volatility changes and correlation breaks (H2, H3, H10, H11 not supported). The fix - a longer window - was found in a smoke test and is reported only as a post-hoc variant.
* **Huber clipping** controlled false alarms under heavy tails but cost the self-starting CUSUM 45% in speed (H6 not supported).
* **Simple two-window tests beat the Bayesian models** on correlation and beta breaks (H11), and the HSMM did not segment better than an HMM (H12).
* **A self-starting GLR without re-baselining** failed completely with repeated changes (73 false alarms per 1,000 points).
* **BOCPD volatility forecasts** were no better than EWMA and worse than GARCH (H15), and no forecaster improved volatility targeting significantly (H16).
* **On real fundamentals**, a naive two-window rule was nearly as reliable as the monitor (X1); outliers delay the detection of later changes (NVIDIA's gross margin, three quarters); two-quarter decisions can rest on one extreme quarter; and the four-quarter refractory period delayed Celsius's 2025 alert by three quarters.
* **Data bugs found late**: publication dates out of period order (8% of quarterly observations, mostly 2009-2013) and two quarters duplicated by one-day date differences; both were fixed and every affected result re-run before this report.

## 6. Limitations

* **Small samples.** Quarterly fundamentals give 10 to 75 observations per series; every interval is wide, and R1 pools across companies and metrics to have any power at all.
* **Persistence.** Year-over-year growth rates overlap and margins are persistent, so the i.i.d. mean-shift model cuts slow drifts into regimes; E4 shows how badly i.i.d.-calibrated thresholds behave under autocorrelation. The real-data monitor therefore raises many statistical alarms, and the economic classification does the filtering.
* **Refractory period.** After an alarm the rule cannot fire again for one window (four quarters, 26 weeks), which delays a second change that follows quickly.
* **Outliers.** One-off charges look like level shifts for two quarters, and a regime that absorbed them detects the next change late or not at all.
* **Revisions.** FRED series are latest vintages; only their publication lag is modelled.
* **Coverage.** Standard us-gaap tags only; some lines stop being tagged (Coherent's operating income after 2024) or are defined differently (FTAI's cost of sales, Caterpillar's Financial Products revenue).
* **Third-party prices.** Market statistics are published only in derived form, so the market charts cannot be rebuilt from this repository without downloading the data again.
* **Post-hoc material.** The w = 50 variants and checks X1 and X2 were added after results were seen; they are exploratory.
* **No live use.** Thresholds were calibrated to synthetic false-alarm rates; nothing has been tested prospectively.

## 7. Reproduce

```bash
pip install -e ".[dev]"
export FTM_GENERIC_UA=1                      # or SEC_USER_AGENT="Name email" as SEC asks
python scripts/fetch_data.py                 # data/ (git-ignored), provenance.jsonl
python scripts/calibrate_monitor.py          # results/calibration/monitor_thresholds.json
python scripts/run_monitors.py               # results/monitor/
FTM_WORKERS=6 python scripts/run_experiments.py --exp all
python scripts/make_figures.py && python scripts/make_report_figures.py
python scripts/write_report.py && python scripts/export_integrations.py && python scripts/export_web.py
```

Synthetic experiments are deterministic given their seeds; real-data results depend on the download date (SEC facts and FRED
series are revised and extended).
