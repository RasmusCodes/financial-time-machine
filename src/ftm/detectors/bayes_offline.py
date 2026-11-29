"""Exact Bayesian multiple change-point analysis (Fearnhead 2006) and a brute-force check.

Model (product partition)
-------------------------
Regimes are independent given the change points; regime lengths follow a prior g(ell) (geometric with
probability p of a change after each observation by default); within a regime the data have a conjugate model,
so each segment y[a:b] has a closed-form marginal likelihood P(a, b) = p(y_a..y_{b-1}). The last regime is
censored: we only know that it lasted at least as long as observed, with probability S(ell) = P(L >= ell).

Recursions (indices are 0-based; a regime y[a:b] starts at a and ends before b)
------------------------------------------------------------------------------
Backward:  Q(a) = P(y[a:n] | a regime starts at a)
         = sum_{b = a+1}^{n-1} P(a, b) g(b - a) Q(b)  +  P(a, n) S(n - a),        Q(n) = 1.
Forward:   F(b) = P(y[0:b], a regime starts at b)
         = sum_{a < b} F(a) P(a, b) g(b - a),                                       F(0) = 1.
Evidence:  p(y) = Q(0).
Posterior probability that a regime starts at i (a change point at i):  F(i) Q(i) / Q(0)
    (given a change at i, the data before and after are independent - that is what makes this exact).
Sampling:  given a regime starting at a, its end b is drawn with probability P(a, b) g(b - a) Q(b) / Q(a)
           (or "runs to the end" with probability P(a, n) S(n - a) / Q(a)).

Everything is computed in logs; the cost is O(n^2) segment evaluations, each O(1) from cumulative sums.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ..core.numerics import logsumexp
from .models import (GaussianKnownVariance, NormalInverseGamma, ZeroMeanNormalIG, segment_log_marginal_known_var,
                     segment_log_marginal_nig, segment_log_marginal_zero_mean)


def segment_logml_matrix(y, model) -> np.ndarray:
    """L[a, b] = log p(y[a:b]) for 0 <= a < b <= n (upper triangle; -inf elsewhere)."""
    y = np.asarray(y, dtype=float)
    n = y.size
    a = np.arange(n + 1)[:, None]
    b = np.arange(n + 1)[None, :]
    cnt = (b - a).astype(float)
    valid = cnt > 0
    c1 = np.concatenate([[0.0], np.cumsum(y)])
    c2 = np.concatenate([[0.0], np.cumsum(y * y)])
    s1 = c1[None, :] - c1[:, None]
    s2 = c2[None, :] - c2[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        if isinstance(model, NormalInverseGamma):
            L = segment_log_marginal_nig(np.where(valid, cnt, 1.0), s1, s2, model.mu0, model.kappa0, model.alpha0,
                                         model.beta0)
        elif isinstance(model, ZeroMeanNormalIG):
            cq = np.concatenate([[0.0], np.cumsum((y - model.mean) ** 2)])
            q = cq[None, :] - cq[:, None]
            L = segment_log_marginal_zero_mean(np.where(valid, cnt, 1.0), q, model.alpha0, model.beta0)
        elif isinstance(model, GaussianKnownVariance):
            L = segment_log_marginal_known_var(np.where(valid, cnt, 1.0), s1, s2, model.m0, model.v0, model.sigma2)
        else:
            raise TypeError("closed-form segment marginal not implemented for " + type(model).__name__)
    return np.where(valid, L, -np.inf)


@dataclass
class FearnheadResult:
    n: int
    cp_prob: np.ndarray            # (n,) posterior probability that a regime starts at i (cp_prob[0] = 1)
    log_evidence: float
    logQ: np.ndarray
    logF: np.ndarray
    map_changepoints: np.ndarray
    n_cp_pmf: np.ndarray | None = None

    def sample(self, L, log_g, log_S, n_samples: int = 100, rng=None) -> list[np.ndarray]:
        """Draw change-point sets from the exact posterior."""
        rng = np.random.default_rng(rng)
        n = self.n
        out = []
        for _ in range(n_samples):
            a, cps = 0, []
            while a < n:
                b = np.arange(a + 1, n)
                lw = np.concatenate([L[a, b] + log_g[b - a] + self.logQ[b], [L[a, n] + log_S[n - a]]])
                w = np.exp(lw - logsumexp(lw))
                j = rng.choice(lw.size, p=w / w.sum())
                if j == lw.size - 1:
                    break
                a = int(b[j])
                cps.append(a)
            out.append(np.asarray(cps, dtype=int))
        return out


def _length_priors(n, p_change=None, hazard=None):
    """log g(ell) and log S(ell) for ell = 0..n (index = length; ell = 0 unused)."""
    ell = np.arange(n + 1, dtype=float)
    if hazard is not None:
        g = np.asarray(hazard.length_pmf(np.maximum(ell, 1)), dtype=float)
        S = np.asarray(hazard.survival(np.maximum(ell, 1)), dtype=float)
    else:
        p = float(p_change)
        g = p * (1.0 - p) ** (np.maximum(ell, 1) - 1.0)
        S = (1.0 - p) ** (np.maximum(ell, 1) - 1.0)
    with np.errstate(divide="ignore"):
        log_g, log_S = np.log(g), np.log(S)
    log_g[0] = log_S[0] = -np.inf
    return log_g, log_S


def fearnhead(y, model, p_change: float | None = 0.05, hazard=None, max_segments: int | None = None) -> FearnheadResult:
    """Exact posterior over segmentations; ``max_segments`` also returns the posterior pmf of the number of changes."""
    y = np.asarray(y, dtype=float)
    n = y.size
    L = segment_logml_matrix(y, model)
    log_g, log_S = _length_priors(n, p_change, hazard)
    logQ = np.full(n + 1, -np.inf)
    logQ[n] = 0.0
    for a in range(n - 1, -1, -1):
        b = np.arange(a + 1, n)
        terms = L[a, b] + log_g[b - a] + logQ[b]
        logQ[a] = logsumexp(np.concatenate([terms, [L[a, n] + log_S[n - a]]]))
    logF = np.full(n + 1, -np.inf)
    logF[0] = 0.0
    for b in range(1, n):
        a = np.arange(0, b)
        logF[b] = logsumexp(logF[a] + L[a, b] + log_g[b - a])
    cp = np.exp(logF[:n] + logQ[:n] - logQ[0])
    cp[0] = 1.0
    # MAP segmentation (max-product version of the forward recursion, with the censored final regime)
    V = np.full(n + 1, -np.inf)
    V[0] = 0.0
    arg = np.zeros(n + 1, dtype=int)
    for b in range(1, n + 1):
        a = np.arange(0, b)
        lg = log_S[b - a] if b == n else log_g[b - a]
        vals = V[a] + L[a, b] + lg
        j = int(np.argmax(vals))
        V[b], arg[b] = vals[j], a[j]
    cps, t = [], n
    while t > 0:
        t = int(arg[t])
        if t > 0:
            cps.append(t)
    n_cp = None
    if max_segments is not None:
        n_cp = _n_changes_pmf(L, log_g, log_S, n, max_segments, logQ[0])
    return FearnheadResult(n=n, cp_prob=cp, log_evidence=float(logQ[0]), logQ=logQ, logF=logF,
                           map_changepoints=np.asarray(sorted(cps), dtype=int), n_cp_pmf=n_cp)


def _n_changes_pmf(L, log_g, log_S, n, k_max, log_ev):
    """Posterior P(number of change points = k), k = 0..k_max - 1, by a forward recursion with a count index."""
    Fk = np.full((k_max, n + 1), -np.inf)        # Fk[k, b]: regime k+1 starts at b, i.e. k changes so far
    Fk[0, 0] = 0.0
    for k in range(1, k_max):
        for b in range(1, n):
            a = np.arange(0, b)
            Fk[k, b] = logsumexp(Fk[k - 1, a] + L[a, b] + log_g[b - a])
    out = np.zeros(k_max)
    for k in range(k_max):
        a = np.arange(0, n)
        out[k] = np.exp(logsumexp(Fk[k, a] + L[a, n] + log_S[n - a]) - log_ev)
    return out


def enumerate_posterior(y, model, p_change: float = 0.05, hazard=None):
    """Brute force over all 2^(n-1) segmentations (n <= ~14). Returns (cp_prob, log_evidence).

    Prior of a segmentation with regimes of lengths l_1..l_m: prod_{j<m} g(l_j) * S(l_m).
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    if n > 16:
        raise ValueError("enumeration is exponential; use n <= 16")
    log_g, log_S = _length_priors(n, p_change, hazard)
    logs, sets = [], []
    for m in range(0, n):
        for cps in combinations(range(1, n), m):
            edges = (0,) + cps + (n,)
            lp = 0.0
            for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
                lp += model.log_marginal(y[a:b])
                lp += log_S[b - a] if j == len(edges) - 2 else log_g[b - a]
            logs.append(lp)
            sets.append(cps)
    logs = np.asarray(logs)
    ev = logsumexp(logs)
    w = np.exp(logs - ev)
    cp = np.zeros(n)
    cp[0] = 1.0
    for wi, cps in zip(w, sets):
        for c in cps:
            cp[c] += wi
    return cp, float(ev)


def enumerate_last_start_posterior(y, model, p_change: float = 0.05):
    """P(the final regime starts at s | y) by brute force - what BOCPD's run-length posterior must equal."""
    y = np.asarray(y, dtype=float)
    n = y.size
    log_g, log_S = _length_priors(n, p_change, None)
    acc = np.full(n, -np.inf)
    for m in range(0, n):
        for cps in combinations(range(1, n), m):
            edges = (0,) + cps + (n,)
            lp = 0.0
            for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
                lp += model.log_marginal(y[a:b])
                lp += log_S[b - a] if j == len(edges) - 2 else log_g[b - a]
            s = edges[-2]
            acc[s] = np.logaddexp(acc[s], lp)
    return np.exp(acc - logsumexp(acc))
