"""Likelihood-ratio tests for a structural change.

Single change in a Gaussian series (offline)
--------------------------------------------
For a candidate split after tau observations, the generalised likelihood ratio compares the best fit with
separate parameters on x_1..x_tau and x_{tau+1}..x_n to the best single fit. For a mean change with known sigma,

    2 log Lambda(tau) = tau (n - tau) / n * (xbar_1 - xbar_2)^2 / sigma^2,

and the test statistic is the maximum over tau. Because tau is chosen by maximisation, the statistic is NOT
chi-square: under H0 the scaled partial-sum process converges to a Brownian bridge B(u), and
max 2 log Lambda behaves like sup_u B(u)^2 / (u (1 - u)), which diverges unless u is trimmed away from 0 and 1.
Two standard ways out:

* the *unweighted* CUSUM statistic max_k |S_k - (k/n) S_n| / (sigma sqrt(n)) -> sup |B(u)|, whose
  distribution is Kolmogorov's (``scipy.stats.kstwobign``);
* the trimmed sup-LR / sup-F statistic over u in [pi0, 1 - pi0], with Andrews' (1993) critical values, which we
  simulate here from Brownian motion and check against his table (e.g. 8.68 at 5% for one parameter, 15% trim).

For small samples, p-values by Monte Carlo under the Gaussian null are exact up to simulation error (the
unknown-variance statistics are pivotal), and are what ``single_change_test`` reports.

Online: window-limited GLR (Willsky & Jones 1976; Lai 1995)
-----------------------------------------------------------
For standardised data with unknown post-change mean, maximising the LR over the post-change mean gives
    g_t = max_{t - W <= k < t} (S_t - S_k)^2 / (2 (t - k)),
a CUSUM that does not need the shift size in advance.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .base import OnlineResult


def _cum(x):
    x = np.asarray(x, dtype=float)
    return np.concatenate([[0.0], np.cumsum(x)]), np.concatenate([[0.0], np.cumsum(x * x)])


def mean_change_profile(x, sigma: float | None = None) -> np.ndarray:
    """2 log Lambda for a change in mean after tau = 1..n-1 observations (entry tau - 1).

    sigma known: tau (n - tau)/n (xbar1 - xbar2)^2 / sigma^2.
    sigma unknown (common variance): n log(s0^2 / s1^2(tau)) with MLE variances.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    c1, c2 = _cum(x)
    tau = np.arange(1, n)
    m1 = c1[tau] / tau
    m2 = (c1[n] - c1[tau]) / (n - tau)
    if sigma is not None:
        return tau * (n - tau) / n * (m1 - m2) ** 2 / sigma ** 2
    rss0 = c2[n] - c1[n] ** 2 / n
    rss1 = (c2[tau] - c1[tau] ** 2 / tau) + ((c2[n] - c2[tau]) - (c1[n] - c1[tau]) ** 2 / (n - tau))
    return n * np.log(np.maximum(rss0, 1e-300) / np.maximum(rss1, 1e-300))


def var_change_profile(x, mean: float | None = 0.0) -> np.ndarray:
    """2 log Lambda for a change in variance (known mean, or a common estimated mean if mean is None)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    mu = float(np.mean(x)) if mean is None else float(mean)
    q = np.concatenate([[0.0], np.cumsum((x - mu) ** 2)])
    tau = np.arange(1, n)
    v0 = q[n] / n
    v1 = np.maximum(q[tau] / tau, 1e-300)
    v2 = np.maximum((q[n] - q[tau]) / (n - tau), 1e-300)
    return n * np.log(max(v0, 1e-300)) - tau * np.log(v1) - (n - tau) * np.log(v2)


def meanvar_change_profile(x) -> np.ndarray:
    """2 log Lambda for a change in both mean and variance."""
    x = np.asarray(x, dtype=float)
    n = x.size
    c1, c2 = _cum(x)
    tau = np.arange(1, n)
    v0 = max((c2[n] - c1[n] ** 2 / n) / n, 1e-300)
    v1 = np.maximum((c2[tau] - c1[tau] ** 2 / tau) / tau, 1e-300)
    v2 = np.maximum(((c2[n] - c2[tau]) - (c1[n] - c1[tau]) ** 2 / (n - tau)) / (n - tau), 1e-300)
    return n * np.log(v0) - tau * np.log(v1) - (n - tau) * np.log(v2)


_PROFILES = {"mean": mean_change_profile, "var": var_change_profile, "meanvar": meanvar_change_profile}


def _trimmed_max(profile, n: int, trim: float):
    lo = max(1, int(np.ceil(trim * n)))
    hi = min(n - 1, int(np.floor((1.0 - trim) * n)))
    if hi < lo:
        lo, hi = 1, n - 1
    seg = profile[lo - 1: hi]
    j = int(np.argmax(seg))
    return float(seg[j]), lo + j


def single_change_test(x, kind: str = "mean", trim: float = 0.1, n_mc: int = 2000, rng=None,
                       sigma: float | None = None) -> dict:
    """Sup-LR test of 'no change' against 'one change' with a Monte Carlo p-value under an i.i.d. Gaussian null.

    Returns the statistic, the estimated change index (first index of the new regime) and the p-value.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    f = _PROFILES[kind]
    kwargs = {"sigma": sigma} if kind == "mean" else ({"mean": None} if kind == "var" else {})
    stat, tau = _trimmed_max(f(x, **kwargs), n, trim)
    rng = np.random.default_rng(rng)
    null = np.empty(n_mc)
    for i in range(n_mc):
        z = rng.standard_normal(n)
        if kind == "mean" and sigma is not None:
            z = z * sigma
        null[i] = _trimmed_max(f(z, **kwargs), n, trim)[0]
    p = (1.0 + np.sum(null >= stat)) / (n_mc + 1.0)
    return {"kind": kind, "statistic": stat, "tau": int(tau), "p_value": float(p), "n": n, "trim": trim,
            "null_q95": float(np.quantile(null, 0.95))}


def cusum_ks_test(x, sigma: float | None = None) -> dict:
    """Unweighted CUSUM test for a mean change: sup |B(u)| asymptotics (Kolmogorov distribution).

    stat = max_k |S_k - (k/n) S_n| / (sigma sqrt(n)), S_k partial sums. sigma defaults to the sample sd.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    s = np.cumsum(x - x.mean())
    sd = float(np.std(x, ddof=1)) if sigma is None else float(sigma)
    b = s / (sd * np.sqrt(n))
    k = int(np.argmax(np.abs(b)))
    stat = float(np.abs(b[k]))
    return {"statistic": stat, "tau": k + 1, "p_value": float(stats.kstwobign.sf(stat)), "bridge": b}


def ols_cusum_test(resid, ddof: int = 0) -> dict:
    """Ploberger & Kraemer (1992) OLS-residual CUSUM test; same conventions as statsmodels.breaks_cusumolsresid.

    B(t) = sum_{s<=t} e_s / sqrt(n sigma2_hat) -> Brownian bridge under parameter stability.
    """
    e = np.asarray(resid, dtype=float).ravel()
    n = e.size
    nsig2 = float(np.sum(e ** 2))
    if ddof > 0:
        nsig2 = nsig2 / (n - ddof) * n
    b = np.cumsum(e) / np.sqrt(nsig2)
    stat = float(np.max(np.abs(b)))
    return {"statistic": stat, "p_value": float(stats.kstwobign.sf(stat)), "path": b}


def _ols_rss(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return float(r @ r), beta


def chow_test(y, X, tau: int) -> dict:
    """Chow (1960) F test for a break in all regression coefficients after observation tau (known break date)."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, q = X.shape
    rss_r, _ = _ols_rss(y, X)
    rss1, b1 = _ols_rss(y[:tau], X[:tau])
    rss2, b2 = _ols_rss(y[tau:], X[tau:])
    rss_u = rss1 + rss2
    F = ((rss_r - rss_u) / q) / (rss_u / (n - 2 * q))
    return {"F": float(F), "p_value": float(stats.f.sf(F, q, n - 2 * q)), "df": (q, n - 2 * q),
            "beta_before": b1.tolist(), "beta_after": b2.tolist()}


def sup_f_test(y, X, trim: float = 0.15, crit: dict | None = None) -> dict:
    """Quandt-Andrews sup-F: the Chow F maximised over break dates in [trim n, (1 - trim) n].

    ``crit`` can hold critical values from :func:`andrews_critical_values`; the p-value is not computed here.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, q = X.shape
    lo = max(q + 1, int(np.ceil(trim * n)))
    hi = min(n - q - 1, int(np.floor((1 - trim) * n)))
    rss_r, _ = _ols_rss(y, X)
    Fs = np.full(n, np.nan)
    for tau in range(lo, hi + 1):
        r1, _ = _ols_rss(y[:tau], X[:tau])
        r2, _ = _ols_rss(y[tau:], X[tau:])
        ru = r1 + r2
        Fs[tau] = ((rss_r - ru) / q) / (ru / (n - 2 * q))
    tau_hat = int(np.nanargmax(Fs))
    out = {"sup_F": float(Fs[tau_hat]), "tau": tau_hat, "F_path": Fs, "q": q, "trim": trim}
    if crit:
        out["critical_values"] = crit
        out["reject_5pct"] = bool(out["sup_F"] > crit.get(0.05, np.inf))
    return out


def andrews_critical_values(q: int = 1, trim: float = 0.15, n_sim: int = 20000, n_grid: int = 2000, rng=None,
                            levels=(0.10, 0.05, 0.01)) -> dict:
    """Simulate sup_{u in [trim, 1-trim]} ||W(u) - u W(1)||^2 / (u (1 - u)) / q for a q-dim Brownian motion W.

    This is the asymptotic null distribution of sup-F (Andrews 1993, Table 1 reports e.g. 7.12 / 8.68 / 12.16
    for q = 1, 15% trimming). The Brownian motion is approximated by scaled Gaussian random-walk partial sums.
    """
    rng = np.random.default_rng(rng)
    u = np.arange(1, n_grid) / n_grid          # interior grid points (u = 1 would divide by zero)
    keep = (u >= trim) & (u <= 1 - trim)
    stats_ = np.empty(n_sim)
    chunk = 500
    for s0 in range(0, n_sim, chunk):
        m = min(chunk, n_sim - s0)
        W = np.cumsum(rng.standard_normal((m, q, n_grid)), axis=2) / np.sqrt(n_grid)
        B = W[:, :, :-1] - u[None, None, :] * W[:, :, -1:]
        val = np.sum(B ** 2, axis=1) / (u * (1 - u))[None, :] / q
        stats_[s0:s0 + m] = val[:, keep].max(axis=1)
    return {lv: float(np.quantile(stats_, 1 - lv)) for lv in levels}


def glr_mean_online(z, window: int = 100, min_post: int = 1, threshold: float = 10.0, restart: bool = True) -> OnlineResult:
    """Window-limited GLR for a mean shift of unknown size in standardised data (pre-change N(0, 1))."""
    z = np.asarray(z, dtype=float)
    T = z.size
    g = np.full(T, np.nan)
    alarms, locs = [], []
    origin = 0
    S = np.concatenate([[0.0], np.cumsum(np.nan_to_num(z))])
    for t in range(T):
        lo = max(origin, t + 1 - window)
        hi = t + 1 - min_post
        if hi < lo:
            continue
        k = np.arange(lo, hi + 1)               # change after k observations: post-change sample z_k..z_t
        m = t + 1 - k
        vals = (S[t + 1] - S[k]) ** 2 / (2.0 * m)
        j = int(np.argmax(vals))
        g[t] = vals[j]
        if g[t] >= threshold:
            alarms.append(t)
            locs.append(int(k[j]))
            if restart:
                origin = t + 1
    return OnlineResult(name="glr", statistic=g, threshold=float(threshold), alarms=np.asarray(alarms, dtype=int),
                        locations=np.asarray(locs, dtype=int), extra={"window": window})
