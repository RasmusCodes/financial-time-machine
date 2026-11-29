"""Log-space arithmetic and densities.

Everything Bayesian in this package works with log probabilities. Multiplying thousands of densities underflows
double precision (the smallest positive double is about 1e-308), so sums of probabilities are computed with the
log-sum-exp identity

    log sum_i exp(a_i) = m + log sum_i exp(a_i - m),   m = max_i a_i,

which keeps the largest term at exp(0) = 1 and loses only terms that are negligible anyway.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

LOG_2PI = float(np.log(2.0 * np.pi))


def logsumexp(a, axis=None):
    """Stable log(sum(exp(a))) along ``axis``; -inf entries are allowed (they contribute zero mass)."""
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return -np.inf
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    if axis is None:
        return float(out.reshape(()))
    return np.squeeze(out, axis=axis)


def log_normalize(a):
    """Return (a - logsumexp(a), logsumexp(a)): normalised log probabilities and the log normaliser."""
    z = logsumexp(a)
    return np.asarray(a, dtype=float) - z, z


def normal_logpdf(x, mean, var):
    """log N(x; mean, var), broadcasting."""
    x = np.asarray(x, dtype=float)
    return -0.5 * (LOG_2PI + np.log(var) + (x - mean) ** 2 / var)


def student_t_logpdf(x, df, loc, scale2):
    """log density of a Student-t with ``df`` degrees of freedom, location ``loc`` and squared scale ``scale2``.

    p(x) = Gamma((v+1)/2) / (Gamma(v/2) sqrt(v pi s2)) * (1 + (x-m)^2 / (v s2))^(-(v+1)/2)
    """
    x = np.asarray(x, dtype=float)
    df = np.asarray(df, dtype=float)
    z2 = (x - loc) ** 2 / scale2
    return (gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df) - 0.5 * np.log(df * np.pi * scale2)
            - 0.5 * (df + 1.0) * np.log1p(z2 / df))


def mvt_logpdf(x, df, scale):
    """Zero-location multivariate Student-t log density, batched.

    x: (d,) observation; df: (R,) degrees of freedom; scale: (R, d, d) scale matrices.
    log p = lgamma((v+d)/2) - lgamma(v/2) - d/2 log(v pi) - 1/2 log|S| - (v+d)/2 log(1 + x' S^-1 x / v)
    """
    x = np.asarray(x, dtype=float)
    d = x.shape[0]
    df = np.asarray(df, dtype=float)
    sign, logdet = np.linalg.slogdet(scale)
    sol = np.linalg.solve(scale, np.broadcast_to(x, scale.shape[:-1])[..., None])[..., 0]
    maha = sol @ x
    return (gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * np.log(df * np.pi) - 0.5 * logdet
            - 0.5 * (df + d) * np.log1p(maha / df))


def neg_binomial_logpmf(k, alpha, beta):
    """Gamma-Poisson predictive: k ~ NB with Gamma(shape alpha, rate beta) mixing.

    p(k) = Gamma(alpha+k) / (Gamma(alpha) k!) * (beta/(beta+1))^alpha * (1/(beta+1))^k
    """
    k = np.asarray(k, dtype=float)
    return (gammaln(alpha + k) - gammaln(alpha) - gammaln(k + 1.0) + alpha * np.log(beta / (beta + 1.0))
            - k * np.log(beta + 1.0))


def mad(x) -> float:
    """Median absolute deviation scaled to estimate a Gaussian standard deviation (x 1.4826)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(1.482602218505602 * np.median(np.abs(x - np.median(x))))


def robust_scale(x) -> float:
    """Noise scale that ignores level shifts: MAD of first differences / sqrt(2).

    If x_t = mu_t + e_t with a piecewise-constant mu_t, then x_t - x_{t-1} = e_t - e_{t-1} except at the few change
    points, so the differences have standard deviation sqrt(2) * sigma and the median ignores the jumps.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return float(np.std(x)) if x.size > 1 else float("nan")
    s = mad(np.diff(x)) / np.sqrt(2.0)
    if not np.isfinite(s) or s <= 0:
        s = float(np.std(x))
    return s


def huber_clip(z, c: float = 3.0):
    """Clip standardised values to [-c, c] (the Huber influence function). Limits the pull of a single outlier."""
    return np.clip(np.asarray(z, dtype=float), -c, c)
