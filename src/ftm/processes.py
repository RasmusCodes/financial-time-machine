"""Estimating the statistical process behind a series before testing it for changes.

Every detector here assumes something about the noise - usually i.i.d. Gaussian within a regime. Financial
series break that in three common ways, and each has a fix:

* autocorrelation (margins, spreads and volatility are persistent): CUSUM-type statistics accumulate positively
  correlated noise and fire far too often. Diagnose with the lag-1 autocorrelation *within* regimes and the
  Ljung-Box test; fix by prewhitening, e_t = x_t - phi x_{t-1}.
* heavy tails (returns, one-off accounting items): a single large value looks like a level shift. Diagnose with
  excess kurtosis and Jarque-Bera; fix with a robust scale (MAD of differences) and Huber clipping.
* level shifts inflate naive estimates: the sample standard deviation and autocorrelation of a series with a
  break mix noise with the break. ``robust_scale`` (MAD of first differences / sqrt 2) and within-regime
  autocorrelation (after removing regime means found by PELT) avoid that.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .core.numerics import mad, robust_scale


def acf(x, nlags: int = 4) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    x = x - x.mean()
    d = float(x @ x)
    if d <= 0:
        return np.zeros(nlags)
    return np.array([float(x[k:] @ x[:-k]) / d for k in range(1, nlags + 1)])


def ljung_box(x, lags: int = 4) -> tuple[float, float]:
    """Q = n (n + 2) sum_k r_k^2 / (n - k) ~ chi2(lags) under white noise."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n <= lags + 1:
        return float("nan"), float("nan")
    r = acf(x, lags)
    q = n * (n + 2) * float(np.sum(r ** 2 / (n - np.arange(1, lags + 1))))
    return q, float(stats.chi2.sf(q, lags))


def ar1(x) -> tuple[float, float]:
    """OLS AR(1) on the demeaned series: (phi, innovation sd)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return float("nan"), float("nan")
    y = x - x.mean()
    phi = float(y[1:] @ y[:-1] / max(y[:-1] @ y[:-1], 1e-300))
    e = y[1:] - phi * y[:-1]
    return phi, float(np.std(e, ddof=1))


def within_regime_residuals(x, changepoints) -> np.ndarray:
    """x minus its regime means (NaN-safe)."""
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    edges = [0] + [int(c) for c in changepoints] + [x.size]
    for a, b in zip(edges[:-1], edges[1:]):
        seg = x[a:b]
        out[a:b] = seg - np.nanmean(seg) if np.isfinite(seg).any() else np.nan
    return out


def describe_process(x, changepoints=None) -> dict:
    """Summary used by the company monitor to pick preprocessing and report the noise model."""
    x = np.asarray(x, dtype=float)
    xf = x[np.isfinite(x)]
    n = xf.size
    out = {"n": int(n)}
    if n < 4:
        return out
    out.update({"mean": float(xf.mean()), "sd": float(xf.std(ddof=1)), "median": float(np.median(xf)),
                "mad_sd": mad(xf), "robust_noise_sd": robust_scale(xf),
                "skew": float(stats.skew(xf)), "excess_kurtosis": float(stats.kurtosis(xf))})
    out["jarque_bera_p"] = float(stats.jarque_bera(xf).pvalue) if n >= 8 else float("nan")
    r = acf(xf, min(4, n - 2))
    out["acf"] = [float(v) for v in r]
    out["ljung_box_p"] = ljung_box(xf, min(4, n // 3))[1] if n >= 8 else float("nan")
    phi, s = ar1(xf)
    out["ar1_phi_levels"], out["ar1_sd_levels"] = phi, s
    if changepoints is not None:
        res = within_regime_residuals(x, changepoints)
        rf = res[np.isfinite(res)]
        phi_w, s_w = ar1(rf)
        out["ar1_phi_within"] = phi_w
        out["within_sd"] = float(np.std(rf, ddof=1)) if rf.size > 2 else float("nan")
        out["within_excess_kurtosis"] = float(stats.kurtosis(rf)) if rf.size > 4 else float("nan")
    phi_use = out.get("ar1_phi_within", phi)
    kurt = out.get("within_excess_kurtosis", out["excess_kurtosis"])
    notes = []
    if np.isfinite(phi_use) and abs(phi_use) > 0.3:
        notes.append(f"persistent noise (phi {phi_use:.2f}): thresholds calibrated on i.i.d. noise will fire too often")
    if np.isfinite(kurt) and kurt > 3:
        notes.append(f"heavy tails (excess kurtosis {kurt:.1f}): single outliers can trigger mean-shift detectors")
    out["noise_model"] = ("AR(1) Gaussian" if np.isfinite(phi_use) and abs(phi_use) > 0.3 else "i.i.d. Gaussian") + \
        (" with heavy tails" if np.isfinite(kurt) and kurt > 3 else "")
    out["notes"] = notes
    return out


def prewhiten(x, phi: float) -> np.ndarray:
    """e_t = (x_t - m) - phi (x_{t-1} - m) with e_0 = (x_0 - m) sqrt(1 - phi^2) (stationary start)."""
    x = np.asarray(x, dtype=float)
    m = np.nanmean(x)
    y = x - m
    e = np.empty_like(y)
    e[0] = y[0] * np.sqrt(max(1.0 - phi * phi, 1e-12))
    e[1:] = y[1:] - phi * y[:-1]
    return e
