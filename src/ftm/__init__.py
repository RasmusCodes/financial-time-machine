"""Financial Time Machine: structural-change detection for financial time series.

Every detector in :mod:`ftm.detectors` is implemented from scratch with NumPy/SciPy special functions and is
checked in the test suite against a brute-force computation, an exact Markov-chain result, or a production
library (ruptures, hmmlearn, statsmodels, river).

Sub-packages
------------
ftm.detectors   CUSUM, Page-Hinkley, SPRT / Shiryaev-Roberts, likelihood-ratio tests, BOCPD, PELT and friends,
                Bayesian offline segmentation (Fearnhead), hidden semi-Markov models, rolling-window baselines
ftm.data        SEC XBRL (point in time), market data, FRED/ALFRED, Federal Reserve, CSV upload, provenance
ftm.monitor     company research module: per-series process estimates, change points, regimes, evidence
ftm.alerts      alert rules; statistical anomaly vs economically meaningful change
ftm.experiments synthetic and real-data experiments (detection delay, false alarms, precision/recall, ...)
"""
from __future__ import annotations

__version__ = "0.1.0"
MODEL_VERSION = "ftm-0.1.0"

__all__ = ["__version__", "MODEL_VERSION"]
