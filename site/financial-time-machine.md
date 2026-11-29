---
title: "Financial Time Machine: when did the economics change?"
subtitle: Structural-change detection for company fundamentals and markets - CUSUM, Bayesian online change points, PELT and hidden semi-Markov models built from scratch, replayed at filing dates, with pre-registered tests of what works.
date: 2026-11-29
draft: false
featured: false
toc: false
tags: [change points, time series, Bayesian statistics, fundamentals, alternative data, python, javascript]
category: Alternative data
status: done
period: Nov 2026
stack: [Python, JavaScript]
highlights:
  - {label: "Series monitored point in time", value: "__N_SERIES__"}
  - {label: "Detectors checked against brute force or libraries", value: "BOCPD and Fearnhead = enumeration; PELT = ruptures; HSMM = hmmlearn"}
  - {label: "Meaningful alerts confirmed over the next 4 quarters", value: "__R1_RATE__"}
  - {label: "Browser engine vs Python", value: "34 of 34 checks match"}
links:
  - {label: "Code on GitHub", url: "https://github.com/RasmusCodes/financial-time-machine"}
  - {label: "Research report", url: "https://github.com/RasmusCodes/financial-time-machine/blob/main/docs/REPORT.md"}
  - {label: "Mathematical tutorial", url: "https://github.com/RasmusCodes/financial-time-machine/blob/main/docs/tutorial/README.md"}
  - {label: "Terminal, full screen", url: "/apps/financial-time-machine/"}
cover: /media/financial-time-machine/cover.png
cover_alt: NVIDIA's year-over-year revenue growth as filed with the SEC from 2009 to 2026, above a heat map of the Bayesian detector's belief about how many quarters the current regime has lasted; the belief collapses to zero at each break, most visibly in mid-2023.
---

__INTRO__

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

__BODY__
