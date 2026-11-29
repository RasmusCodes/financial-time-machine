"""Synthetic series with known change points (the only setting where detection accuracy can be measured exactly).

All generators return ``(x, changepoints)`` where change points are the first index of each new regime.
Noise options reproduce the ways real financial data violate the textbook assumptions:
heavy tails (Student-t scaled to unit variance), autocorrelation (AR(1)), volatility clustering (GARCH(1,1))
and isolated outliers.
"""
from __future__ import annotations

import numpy as np


def unit_noise(n: int, rng, kind: str = "gaussian", df: float = 3.0, phi: float = 0.0,
               garch: tuple[float, float] = (0.08, 0.90), outlier_prob: float = 0.0, outlier_scale: float = 6.0):
    """Zero-mean noise with unit (unconditional) variance."""
    rng = np.random.default_rng(rng)
    if kind == "gaussian":
        e = rng.standard_normal(n)
    elif kind == "t":
        e = rng.standard_t(df, n) / np.sqrt(df / (df - 2.0))
    elif kind == "garch":
        a, b = garch
        omega = 1.0 - a - b
        e = np.empty(n)
        h = 1.0
        z = rng.standard_normal(n)
        for t in range(n):
            e[t] = np.sqrt(h) * z[t]
            h = omega + a * e[t] ** 2 + b * h
    else:
        raise ValueError(kind)
    if phi != 0.0:
        # AR(1) filter scaled so the stationary variance stays 1
        u = np.empty(n)
        prev = rng.standard_normal() * 1.0
        s = np.sqrt(1.0 - phi * phi)
        for t in range(n):
            prev = phi * prev + s * e[t]
            u[t] = prev
        e = u
    if outlier_prob > 0:
        mask = rng.random(n) < outlier_prob
        e = e + mask * rng.choice([-1.0, 1.0], n) * outlier_scale
    return e


def piecewise(segments, rng=None, noise: str = "gaussian", **noise_kw):
    """segments: list of (length, mean, sd). Returns x and the change points."""
    rng = np.random.default_rng(rng)
    lengths = [int(s[0]) for s in segments]
    n = sum(lengths)
    e = unit_noise(n, rng, noise, **noise_kw)
    x = np.empty(n)
    cps, t = [], 0
    for i, (L, mu, sd) in enumerate(segments):
        x[t:t + L] = mu + sd * e[t:t + L]
        t += L
        if i < len(segments) - 1:
            cps.append(t)
    return x, np.asarray(cps, dtype=int)


def single_shift(n: int, tau: int, delta: float, rng=None, kind: str = "mean", **noise_kw):
    """One change at tau: mean shift of ``delta`` sd (kind='mean') or variance ratio ``delta`` (kind='var')."""
    if kind == "mean":
        segs = [(tau, 0.0, 1.0), (n - tau, delta, 1.0)]
    elif kind == "var":
        segs = [(tau, 0.0, 1.0), (n - tau, 0.0, float(np.sqrt(delta)))]
    else:
        raise ValueError(kind)
    if tau <= 0:
        segs = segs[1:]
    if tau >= n:
        segs = segs[:1]
    return piecewise(segs, rng, **noise_kw)


def random_piecewise(n: int, rng=None, mean_len: float = 100.0, min_len: int = 20, shift_sd: float = 2.0,
                     min_shift: float = 0.5, kind: str = "mean", noise: str = "gaussian", **noise_kw):
    """Random regimes: geometric lengths (>= min_len), mean jumps ~ N(0, shift_sd^2) with |jump| >= min_shift
    (kind='mean'), or log-variance jumps (kind='var', sd multiplied by exp(N(0, shift_sd^2)/2))."""
    rng = np.random.default_rng(rng)
    segs = []
    t = 0
    level, sd = 0.0, 1.0
    while t < n:
        L = int(min_len + rng.geometric(1.0 / max(mean_len - min_len, 1.0)))
        L = min(L, n - t)
        segs.append((L, level, sd))
        t += L
        if kind == "mean":
            j = 0.0
            while abs(j) < min_shift:
                j = rng.normal(0.0, shift_sd)
            level += j
        else:
            j = 0.0
            while abs(j) < min_shift:
                j = rng.normal(0.0, shift_sd)
            sd *= float(np.exp(j / 2.0))
    if len(segs) > 1 and segs[-1][0] < min_len // 2:
        L_last = segs.pop()[0]
        L0, m0, s0 = segs[-1]
        segs[-1] = (L0 + L_last, m0, s0)
    return piecewise(segs, rng, noise, **noise_kw)


def correlation_shift(n: int, tau: int, rho0: float, rho1: float, rng=None, vol=(1.0, 1.0)):
    """Bivariate zero-mean normal whose correlation changes from rho0 to rho1 at tau."""
    rng = np.random.default_rng(rng)
    z = rng.standard_normal((n, 2))
    out = np.empty((n, 2))
    for (a, b, r) in ((0, tau, rho0), (tau, n, rho1)):
        L = np.linalg.cholesky(np.array([[1.0, r], [r, 1.0]]))
        out[a:b] = z[a:b] @ L.T
    return out * np.asarray(vol)[None, :], np.asarray([tau], dtype=int)


def beta_shift(n: int, tau: int, beta0: float, beta1: float, noise_sd: float = 1.0, rng=None):
    """y_t = beta x_t + e_t with beta changing at tau; x ~ N(0, 1). Returns (y, x, cps)."""
    rng = np.random.default_rng(rng)
    x = rng.standard_normal(n)
    b = np.where(np.arange(n) < tau, beta0, beta1)
    y = b * x + noise_sd * rng.standard_normal(n)
    return y, x, np.asarray([tau], dtype=int)
