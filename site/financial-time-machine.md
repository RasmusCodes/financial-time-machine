---
title: "Financial Time Machine: when did the economics change?"
subtitle: Structural-change detection for company fundamentals and markets - CUSUM, Bayesian online change points, PELT and hidden semi-Markov models built from scratch, replayed at the dates the data became public, with pre-registered tests of what works.
date: 2026-12-01
draft: false
featured: false
toc: false
tags: [change points, time series, bayesian statistics, fundamentals, alternative data, python, javascript]
category: Alternative data
status: done
period: Nov 2026
stack: [Python, JavaScript]
highlights:
  - {label: "Series replayed at their publication dates", value: "130 (10 companies, industries, markets)"}
  - {label: "Meaningful alerts that held for the next 4 quarters", value: "70% (base rate 53%, naive rule 63%)"}
  - {label: "Detectors checked against brute force or libraries", value: "BOCPD = enumeration, PELT = ruptures, HSMM = hmmlearn"}
  - {label: "Browser engine vs Python", value: "34 of 34 checks match"}
links:
  - {label: "Code on GitHub", url: "https://github.com/RasmusCodes/financial-time-machine"}
  - {label: "Research report", url: "https://github.com/RasmusCodes/financial-time-machine/blob/main/docs/REPORT.md"}
  - {label: "Mathematical tutorial", url: "https://github.com/RasmusCodes/financial-time-machine/blob/main/docs/tutorial/README.md"}
  - {label: "Terminal, full screen", url: "/apps/financial-time-machine/"}
cover: /media/financial-time-machine/cover.png
cover_alt: NVIDIA's year-over-year revenue growth as filed with the SEC from 2009 to 2026, above a heat map of the Bayesian detector's belief about how many quarters the current regime has lasted; the belief collapses to zero at each break, most visibly in mid-2023.
---

A company's growth, margins or customer base can change for good, and the question for an investor is when that became knowable. I built a laboratory for structural-change detection: the classical sequential methods (CUSUM, Page-Hinkley, Wald's SPRT, Shiryaev-Roberts), likelihood-ratio tests, Bayesian online change-point detection, optimal segmentation (PELT), Fearnhead's exact Bayesian segmentation and a hidden semi-Markov model - every one written from scratch, derived step by step in a tutorial, and checked against brute-force enumeration, exact results or a production library.

Then I applied them the way they would have been used at the time. Every quarterly figure from SEC filings carries the date it was filed, and the monitor replays each series filing by filing: what a detector would have flagged, and when, without looking ahead. The terminal below shows all of it. Pick a company and a metric, drag the "as known on" slider to any past date, and see what was knowable then next to what the full history says now. The detector lab and the streaming demo run the same algorithms live in your browser.

<div class="ftm-wrap"><iframe id="ftm-demo" src="/apps/financial-time-machine/index.html?embed=1" title="Financial Time Machine: structural-change research terminal"></iframe></div>

<script>
(function () {
  var frame = document.getElementById("ftm-demo");
  if (!frame) return;
  window.addEventListener("message", function (ev) {
    if (ev.origin !== window.location.origin || ev.source !== frame.contentWindow) return;
    var d = ev.data || {};
    if (d.type === "ftm-height" && d.height > 300) frame.style.height = Math.ceil(d.height) + "px";
  });
  function sendTheme() {
    var t = document.documentElement.getAttribute("data-theme");
    if (t && frame.contentWindow) frame.contentWindow.postMessage({type: "theme", theme: t}, window.location.origin);
  }
  frame.addEventListener("load", sendTheme);
  new MutationObserver(sendTheme).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
})();
</script>

<style>
.ftm-wrap { width: min(1240px, calc(100vw - 32px)); position: relative; left: 50%; transform: translateX(-50%); margin: 28px 0 36px; border: 1px solid var(--rule); border-radius: 12px; overflow: hidden; background: var(--bg); }
.ftm-wrap iframe { display: block; width: 100%; height: 1400px; border: 0; background: transparent; }
@media (max-width: 640px) { .ftm-wrap { width: calc(100vw - 24px); } }
</style>

## What I found

I wrote down the hypotheses before running anything, and kept one documented amendment (a longer alarm window for the Bayesian detector, added after a smoke test) separate from the registered results.

| Question | Result |
|---|---|
| Does the theory hold on simulated data? | Yes. At a matched false-alarm rate, CUSUM and Shiryaev-Roberts built for the true shift detect a one-standard-deviation change fastest (8.6 and 7.3 observations). A self-starting GLR, which needs neither the old mean nor the size of the shift, comes closest (10.0). |
| Is the Bayesian online detector better? | Not as I registered it: alarming on "a change within the last 10 observations" missed 13% of one-standard-deviation shifts. With a 50-observation window it found every shift in 12.1 observations and had the best precision and recall with repeated changes. For correlation and beta breaks, simple two-window tests were faster in every case. |
| How fragile are the thresholds? | Very. Heavy-tailed noise cut the Bayesian detector's false-alarm interval from 500 to 54 observations; autocorrelated noise cut every detector's to 12-38. Prewhitening repaired it. |
| Do alerts on company fundamentals mean anything? | Of the alerts classified as economically meaningful, 70% still held over the next four quarters (212 of 303), against 10% of the statistical anomalies and a 53% base rate. But a naive rule - the last two quarters against the eight before - held 63% of the time with 75% more flags. The detectors add dated, evidenced alerts and a modest gain in reliability, not information the reported numbers lack. |
| Can volatility regimes be traded? | Not on this evidence. For the S&P 500 the Bayesian volatility forecasts tied EWMA and lost to GARCH; volatility targeting with any forecaster gave similar net Sharpe ratios (0.83-0.91 against 0.84 for buy-and-hold, 2016-2026). |
| Stock-bond correlation regimes? | The Bayesian model's density forecasts beat a rolling 52-week estimate (p = 0.008), and the gain comes from adapting to regimes rather than from fat tails. |

Case studies in the report: NVIDIA's 2023 break in revenue growth flagged at the first filing of the new regime; Intel's gross margin falling in three steps; Celsius's 2024 slowdown, and a rule-induced three-quarter delay in flagging its 2025 re-acceleration; an outlier quarter delaying NVIDIA's 2023 margin alert by three quarters; Applied Optoelectronics' largest customer rotating from Amazon (2015-17) through Facebook, Microsoft and ATX Networks to Digicomm (2025).

## Data

Company fundamentals come from SEC XBRL filings, each value with the accession number and filing date of the report that made it public; year-over-year growth uses the comparative the company showed in the same filing, so restatements are handled as they happened. Customer concentration comes from the dimensional facts in 10-K and 10-Q filings. Industry orders, shipments and producer prices come from the Census Bureau and BLS (via FRED), credit spreads from the Federal Reserve, yields from the Treasury. Market prices come from a third-party source and are used only for derived statistics (realised volatility, abnormal volume, correlations); Moody's spreads appear as detector outputs only.

## How it is built

A Python package (`ftm`): the detectors, a point-in-time SEC extraction that derives missing quarters and refuses to splice differently-defined XBRL tags, the company monitor and its alert rules, pre-registered experiments, a REST API and a command line. The terminal is a JavaScript port of the detectors that matches the Python on 34 reference checks. Every experiment writes machine-readable results with commit, seeds and data provenance.

## Limits

- Quarterly series are short (10 to 75 points), persistent and occasionally hit by one-off charges, so many alarms are statistical; the economic classification does the filtering, and the naive-rule comparison shows its gain is modest.
- Thresholds were calibrated on simulated data; nothing has been tested prospectively, and nothing here is an investment signal.
- FRED series are latest vintages; only their publication lag is modelled.
