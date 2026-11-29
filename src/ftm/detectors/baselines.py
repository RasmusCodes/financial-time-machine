"""Rolling-window baselines: what a practitioner would do without a change-point model.

rolling_zscore        |x_t - mean(prev W)| / sd(prev W)          (single-point test: reacts to outliers)
two_window_mean       Welch t between the last w points and the W points before them
two_window_variance   log variance ratio of the same two windows, scaled to a z-score
two_window_correlation Fisher-z difference of the correlations in the two windows
rolling_beta          difference of OLS slopes in the two windows over its standard error

All use past data only (the statistic at t uses x_{t-w-W+1..t}). Alarms fire on the first crossing, then wait
``refractory`` steps (default: the short window) before firing again.
"""
from __future__ import annotations

import numpy as np

from .base import OnlineResult, alarms_from_statistic


def _windows(x, w: int, W: int):
    x = np.asarray(x, dtype=float)
    T = x.size
    for t in range(w + W - 1, T):
        yield t, x[t - w - W + 1: t - w + 1], x[t - w + 1: t + 1]


def rolling_zscore(x, window: int = 20, threshold: float = 3.0, refractory: int | None = None) -> OnlineResult:
    x = np.asarray(x, dtype=float)
    T = x.size
    z = np.full(T, np.nan)
    for t in range(window, T):
        ref = x[t - window: t]
        sd = ref.std(ddof=1)
        if sd > 0:
            z[t] = (x[t] - ref.mean()) / sd
    al = alarms_from_statistic(z, threshold, refractory or window, two_sided=True)
    return OnlineResult("rolling_zscore", z, threshold, al, al.copy(), extra={"window": window})


def two_window_mean(x, w: int = 10, W: int = 40, threshold: float = 4.0, refractory: int | None = None) -> OnlineResult:
    x = np.asarray(x, dtype=float)
    T = x.size
    s = np.full(T, np.nan)
    for t, ref, cur in _windows(x, w, W):
        v = ref.var(ddof=1) / W + cur.var(ddof=1) / w
        if v > 0:
            s[t] = (cur.mean() - ref.mean()) / np.sqrt(v)
    al = alarms_from_statistic(s, threshold, refractory or w, two_sided=True)
    return OnlineResult("two_window_mean", s, threshold, al, np.maximum(al - w + 1, 0), extra={"w": w, "W": W})


def two_window_variance(x, w: int = 20, W: int = 60, threshold: float = 4.0, refractory: int | None = None,
                        mean: float | None = 0.0) -> OnlineResult:
    """z = log(s2_cur / s2_ref) / sqrt(2/w + 2/W): the delta-method standard error of a log variance."""
    x = np.asarray(x, dtype=float)
    T = x.size
    s = np.full(T, np.nan)
    for t, ref, cur in _windows(x, w, W):
        if mean is None:
            v1, v0 = cur.var(ddof=1), ref.var(ddof=1)
        else:
            v1, v0 = np.mean((cur - mean) ** 2), np.mean((ref - mean) ** 2)
        if v0 > 0 and v1 > 0:
            s[t] = np.log(v1 / v0) / np.sqrt(2.0 / w + 2.0 / W)
    al = alarms_from_statistic(s, threshold, refractory or w, two_sided=True)
    return OnlineResult("two_window_variance", s, threshold, al, np.maximum(al - w + 1, 0), extra={"w": w, "W": W})


def two_window_correlation(x1, x2, w: int = 30, W: int = 90, threshold: float = 4.0,
                           refractory: int | None = None) -> OnlineResult:
    a = np.asarray(x1, dtype=float)
    b = np.asarray(x2, dtype=float)
    T = a.size
    s = np.full(T, np.nan)
    for t in range(w + W - 1, T):
        r0 = np.corrcoef(a[t - w - W + 1: t - w + 1], b[t - w - W + 1: t - w + 1])[0, 1]
        r1 = np.corrcoef(a[t - w + 1: t + 1], b[t - w + 1: t + 1])[0, 1]
        z0, z1 = np.arctanh(np.clip(r0, -0.999999, 0.999999)), np.arctanh(np.clip(r1, -0.999999, 0.999999))
        s[t] = (z1 - z0) / np.sqrt(1.0 / (w - 3) + 1.0 / (W - 3))
    al = alarms_from_statistic(s, threshold, refractory or w, two_sided=True)
    return OnlineResult("two_window_correlation", s, threshold, al, np.maximum(al - w + 1, 0), extra={"w": w, "W": W})


def rolling_beta(y, x, w: int = 30, W: int = 90, threshold: float = 4.0, refractory: int | None = None) -> OnlineResult:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    T = y.size
    s = np.full(T, np.nan)

    def ols(yy, xx):
        X = np.column_stack([np.ones_like(xx), xx])
        b, *_ = np.linalg.lstsq(X, yy, rcond=None)
        r = yy - X @ b
        s2 = r @ r / (len(yy) - 2)
        cov = s2 * np.linalg.inv(X.T @ X)
        return b[1], cov[1, 1]

    for t in range(w + W - 1, T):
        b0, v0 = ols(y[t - w - W + 1: t - w + 1], x[t - w - W + 1: t - w + 1])
        b1, v1 = ols(y[t - w + 1: t + 1], x[t - w + 1: t + 1])
        s[t] = (b1 - b0) / np.sqrt(v0 + v1)
    al = alarms_from_statistic(s, threshold, refractory or w, two_sided=True)
    return OnlineResult("rolling_beta", s, threshold, al, np.maximum(al - w + 1, 0), extra={"w": w, "W": W})
