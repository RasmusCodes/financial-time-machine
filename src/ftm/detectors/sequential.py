"""Sequential hypothesis testing: Wald's SPRT, its operating characteristics, Shiryaev-Roberts and Shiryaev.

SPRT (Wald 1945)
----------------
Test H0: f = f0 against H1: f = f1 one observation at a time. With Lambda_n = sum_{i<=n} log f1(x_i)/f0(x_i):
continue while b < Lambda_n < a, accept H1 when Lambda_n >= a, accept H0 when Lambda_n <= b. Wald's boundaries

    a = log((1 - beta) / alpha),   b = log(beta / (1 - alpha))

come from ignoring the overshoot: at stopping, Lambda is *at least* a, so alpha <= exp(-a)(1 - beta), and the
realised error rates are slightly below the nominal ones. Among all tests with error rates (alpha, beta) the SPRT
minimises the expected sample size under both hypotheses (Wald & Wolfowitz 1948).

Operating characteristic (OC) and average sample number (ASN) for a Gaussian mean
--------------------------------------------------------------------------------
s = c (x - m) with c = (mu1 - mu0)/sigma^2 and m = (mu0 + mu1)/2. Under x ~ N(theta, sigma^2) the number h(theta)
!= 0 with E[exp(h s)] = 1 is h = (mu0 + mu1 - 2 theta)/(mu1 - mu0) (h = 1 at mu0, -1 at mu1). Wald's identity gives

    OC(theta)  = P(accept H0) ~ (e^{a h} - 1) / (e^{a h} - e^{b h}),
    ASN(theta) ~ (OC b + (1 - OC) a) / E[s],   E[s] = c (theta - m).

``sprt_markov`` computes the same quantities without the no-overshoot approximation by discretising the random
walk (the method used for CUSUM's ARL), so the approximation error can be seen directly.

Shiryaev-Roberts and Shiryaev's Bayesian procedure
---------------------------------------------------
For change *detection* (not a fixed test), Shiryaev (1963) puts a geometric prior P(tau = k) = rho (1-rho)^{k-1}
on the change time and alarms when the posterior probability of a change, pi_n = P(tau <= n | x_1..x_n), crosses a
threshold:  pi_n = q L_n / (q L_n + (1 - pi_{n-1})(1 - rho)),  q = pi_{n-1} + (1 - pi_{n-1}) rho,  L_n = f1/f0(x_n).
Letting rho -> 0 and rescaling gives the Shiryaev-Roberts statistic R_n = (1 + R_{n-1}) L_n.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .base import OnlineResult


def wald_boundaries(alpha: float, beta: float) -> tuple[float, float]:
    """(a, b): upper and lower log-likelihood-ratio boundaries."""
    return float(np.log((1.0 - beta) / alpha)), float(np.log(beta / (1.0 - alpha)))


def gaussian_llr(x, mu0: float, mu1: float, sigma: float):
    """log N(x; mu1, s2) - log N(x; mu0, s2) = (mu1 - mu0)/s2 * (x - (mu0 + mu1)/2)."""
    return (mu1 - mu0) / sigma ** 2 * (np.asarray(x, dtype=float) - 0.5 * (mu0 + mu1))


@dataclass
class SPRTResult:
    decision: str | None      # "H1", "H0" or None if the data ran out
    n: int                    # observations used
    path: np.ndarray          # Lambda_1..Lambda_n
    a: float
    b: float


def sprt(llr, alpha: float = 0.05, beta: float = 0.05) -> SPRTResult:
    a, b = wald_boundaries(alpha, beta)
    s = np.cumsum(np.asarray(llr, dtype=float))
    for n, v in enumerate(s, start=1):
        if v >= a:
            return SPRTResult("H1", n, s[:n], a, b)
        if v <= b:
            return SPRTResult("H0", n, s[:n], a, b)
    return SPRTResult(None, s.size, s, a, b)


def wald_oc_asn_gaussian(theta, mu0: float, mu1: float, sigma: float, alpha: float, beta: float):
    """Wald's approximations of OC(theta) = P(accept H0) and ASN(theta); vectorised over theta."""
    a, b = wald_boundaries(alpha, beta)
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    c = (mu1 - mu0) / sigma ** 2
    m = 0.5 * (mu0 + mu1)
    h = (mu0 + mu1 - 2.0 * theta) / (mu1 - mu0)
    es = c * (theta - m)
    oc = np.empty_like(theta)
    asn = np.empty_like(theta)
    for i, (hi, ei) in enumerate(zip(h, es)):
        if abs(hi) < 1e-8:
            oc[i] = a / (a - b)
            asn[i] = -a * b / (c * c * sigma * sigma)
        else:
            # P(accept H0) = (e^{a h} - 1)/(e^{a h} - e^{b h})
            oc[i] = np.expm1(a * hi) / (np.exp(a * hi) - np.exp(b * hi))
            asn[i] = (oc[i] * b + (1.0 - oc[i]) * a) / ei
    return oc, asn


def sprt_markov(theta: float, mu0: float, mu1: float, sigma: float, alpha: float, beta: float, m: int = 600):
    """OC and ASN by discretising the continuation region (b, a) into m cells (absorbing boundaries).

    Each increment s ~ N(c (theta - m), c^2 sigma^2). From a cell centre the walk moves into another cell, jumps
    above a (accept H1) or below b (accept H0). Solving (I - Q) N = 1 gives the expected number of steps and
    (I - Q) p = r0 the probability of accepting H0 - with the overshoot included.
    """
    a, b = wald_boundaries(alpha, beta)
    c = (mu1 - mu0) / sigma ** 2
    mean = c * (theta - 0.5 * (mu0 + mu1))
    sd = abs(c) * sigma
    edges = np.linspace(b, a, m + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    z_hi = (edges[None, 1:] - centres[:, None] - mean) / sd
    z_lo = (edges[None, :-1] - centres[:, None] - mean) / sd
    Q = stats.norm.cdf(z_hi) - stats.norm.cdf(z_lo)
    r0 = stats.norm.cdf((b - centres - mean) / sd)          # jump below b -> accept H0
    I = np.eye(m)
    N = np.linalg.solve(I - Q, np.ones(m))
    P0 = np.linalg.solve(I - Q, r0)
    # start at 0: interpolate between the two cells around zero
    j = int(np.clip(np.searchsorted(centres, 0.0), 1, m - 1))
    wgt = (0.0 - centres[j - 1]) / (centres[j] - centres[j - 1])
    oc = (1 - wgt) * P0[j - 1] + wgt * P0[j]
    asn = (1 - wgt) * N[j - 1] + wgt * N[j]
    return float(oc), float(asn)


def shiryaev_roberts(llr, threshold: float, restart: bool = True) -> OnlineResult:
    """R_n = (1 + R_{n-1}) exp(s_n), computed in logs; alarm when log R_n >= log(threshold)."""
    s = np.asarray(llr, dtype=float)
    logR = np.full(s.size, -np.inf)
    lr = -np.inf
    lt = np.log(threshold)
    alarms = []
    for t in range(s.size):
        lr = np.logaddexp(0.0, lr) + s[t]
        logR[t] = lr
        if lr >= lt:
            alarms.append(t)
            if restart:
                lr = -np.inf
    al = np.asarray(alarms, dtype=int)
    return OnlineResult(name="shiryaev_roberts", statistic=logR, threshold=float(lt), alarms=al, locations=al.copy())


def shiryaev(llr, rho: float, threshold: float = 0.95, restart: bool = True) -> OnlineResult:
    """Posterior probability that the change has already happened, with a geometric(rho) prior on its time."""
    s = np.asarray(llr, dtype=float)
    pi = np.zeros(s.size)
    p = 0.0
    alarms = []
    for t in range(s.size):
        q = p + (1.0 - p) * rho
        # work with the odds to avoid overflow: odds_n = q L / ((1 - q))
        log_odds = np.log(q) + s[t] - np.log1p(-q)
        p = 1.0 / (1.0 + np.exp(-log_odds)) if log_odds > -700 else 0.0
        pi[t] = p
        if p >= threshold:
            alarms.append(t)
            if restart:
                p = 0.0
    al = np.asarray(alarms, dtype=int)
    return OnlineResult(name="shiryaev", statistic=pi, threshold=float(threshold), alarms=al, locations=al.copy())
