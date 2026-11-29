"""Multiple change-point segmentation by penalised cost minimisation.

Problem
-------
Choose change points 0 = c_0 < c_1 < ... < c_m < c_{m+1} = n to minimise

    sum_{j=0}^{m} C(y[c_j : c_{j+1}]) + beta * m,

where C is a segment cost (twice the negative maximised log-likelihood, up to constants) and beta penalises each
extra change. With F(t) the optimal value for y[0:t] (and F(0) = -beta), Jackson et al.'s optimal partitioning
recursion is exact:

    F(t) = min_{0 <= s < t} [ F(s) + C(y[s:t]) + beta ].                                     (OP, O(n^2))

PELT (Killick, Fearnhead & Eckley 2012) adds a pruning rule. If for some s

    F(s) + C(y[s:t]) + K >= F(t)        (K = 0 for log-likelihood costs, since C(a:b) + C(b:c) <= C(a:c))

then s can never be the last change point before any future T > t, so it is dropped for good. The answer is
identical to OP; the cost drops to about O(n) when the number of changes grows with n.

Binary segmentation (Scott & Knott 1974) is the greedy alternative: split where the cost falls most, recurse,
stop when no split saves more than beta. Segment neighbourhood (Auger & Lawrence 1989) solves the problem for
every fixed number of changes k = 0..k_max by dynamic programming, which gives the whole cost-vs-k curve.

Segment costs (sufficient statistics via cumulative sums, O(1) per segment)
--------------------------------------------------------------------------
normal mean (known sigma^2):  sum (y - ybar)^2 / sigma^2
normal variance (known mean): n log(sum (y - m)^2 / n)
normal mean and variance:     n log(var_hat)        (biased variance; optional eps as in ruptures)
linear regression y ~ X b:    n log(RSS / n)
"""
from __future__ import annotations

import numpy as np

from .base import Segmentation


class SegmentCost:
    min_size = 1
    n_params = 1

    def fit(self, y):
        raise NotImplementedError

    def cost(self, a, b):
        """Cost of y[a:b]; ``a`` may be an integer array of starts (vectorised), ``b`` an integer end."""
        raise NotImplementedError


class NormalMeanCost(SegmentCost):
    min_size = 1
    n_params = 1

    def __init__(self, sigma2: float = 1.0):
        self.sigma2 = float(sigma2)

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        self.n = y.size
        self.c1 = np.concatenate([[0.0], np.cumsum(y)])
        self.c2 = np.concatenate([[0.0], np.cumsum(y * y)])
        return self

    def cost(self, a, b):
        a = np.asarray(a)
        n = b - a
        s1 = self.c1[b] - self.c1[a]
        s2 = self.c2[b] - self.c2[a]
        return (s2 - s1 * s1 / n) / self.sigma2


class NormalVarCost(SegmentCost):
    min_size = 2
    n_params = 1

    def __init__(self, mean: float = 0.0, eps: float = 1e-12):
        self.mean, self.eps = float(mean), float(eps)

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        self.n = y.size
        self.q = np.concatenate([[0.0], np.cumsum((y - self.mean) ** 2)])
        return self

    def cost(self, a, b):
        a = np.asarray(a)
        n = b - a
        return n * np.log(np.maximum((self.q[b] - self.q[a]) / n, self.eps))


class NormalMeanVarCost(SegmentCost):
    min_size = 2
    n_params = 2

    def __init__(self, eps: float = 1e-12, add: float = 0.0):
        """``add`` is added to the variance (ruptures adds 1e-6); ``eps`` only floors it."""
        self.eps, self.add = float(eps), float(add)

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        self.n = y.size
        self.c1 = np.concatenate([[0.0], np.cumsum(y)])
        self.c2 = np.concatenate([[0.0], np.cumsum(y * y)])
        return self

    def cost(self, a, b):
        a = np.asarray(a)
        n = b - a
        s1 = self.c1[b] - self.c1[a]
        s2 = self.c2[b] - self.c2[a]
        var = np.maximum((s2 - s1 * s1 / n) / n, 0.0) + self.add
        return n * np.log(np.maximum(var, self.eps))


class LinearRegressionCost(SegmentCost):
    """n log(RSS/n) for y ~ X beta within the segment; RSS from cumulative X'X, X'y, y'y (batched solves)."""

    def __init__(self, X, eps: float = 1e-12, ridge: float = 1e-10):
        X = np.asarray(X, dtype=float)
        self.X = X[:, None] if X.ndim == 1 else X
        self.p = self.X.shape[1]
        self.min_size = self.p + 1
        self.n_params = self.p + 1
        self.eps, self.ridge = float(eps), float(ridge)

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        X = self.X
        self.n = y.size
        self.XX = np.concatenate([np.zeros((1, self.p, self.p)), np.cumsum(X[:, :, None] * X[:, None, :], axis=0)])
        self.Xy = np.concatenate([np.zeros((1, self.p)), np.cumsum(X * y[:, None], axis=0)])
        self.yy = np.concatenate([[0.0], np.cumsum(y * y)])
        return self

    def cost(self, a, b):
        a = np.atleast_1d(np.asarray(a))
        n = b - a
        XX = self.XX[b][None] - self.XX[a] + self.ridge * np.eye(self.p)[None]
        Xy = self.Xy[b][None] - self.Xy[a]
        beta = np.linalg.solve(XX, Xy[..., None])[..., 0]
        rss = (self.yy[b] - self.yy[a]) - np.einsum("ij,ij->i", Xy, beta)
        out = n * np.log(np.maximum(rss / n, self.eps))
        return out if out.size > 1 else out


def penalty(kind: str, n: int, n_params: int) -> float:
    """Per-change penalty. 'bic': (p + 1) log n, 'aic': 2 (p + 1), 'hq': 2 (p + 1) log log n.

    p is the number of parameters that change at a change point; the +1 counts the change location.
    """
    k = n_params + 1
    if kind == "bic":
        return float(k * np.log(n))
    if kind == "aic":
        return float(2 * k)
    if kind == "hq":
        return float(2 * k * np.log(np.log(n)))
    raise ValueError(kind)


def _backtrack(last, n):
    cps = []
    t = n
    while t > 0:
        s = int(last[t])
        if s > 0:
            cps.append(s)
        t = s
    return np.asarray(sorted(cps), dtype=int)


def optimal_partitioning(cost: SegmentCost, n: int, beta: float, min_size: int | None = None) -> Segmentation:
    """Exact O(n^2) dynamic programme."""
    ms = max(cost.min_size, 1) if min_size is None else max(min_size, cost.min_size)
    F = np.full(n + 1, np.inf)
    F[0] = -beta
    last = np.zeros(n + 1, dtype=int)
    for t in range(ms, n + 1):
        s = np.arange(0, t - ms + 1)
        s = s[(s == 0) | (s >= ms)]
        vals = F[s] + cost.cost(s, t) + beta
        j = int(np.argmin(vals))
        F[t], last[t] = vals[j], s[j]
    cps = _backtrack(last, n)
    return Segmentation("optimal_partitioning", cps, cost=float(F[n] + beta),
                        extra={"F": F, "beta": beta, "evaluations": int(sum(max(0, t - ms + 1) for t in range(ms, n + 1)))})


def pelt(cost: SegmentCost, n: int, beta: float, min_size: int | None = None, K: float = 0.0) -> Segmentation:
    """PELT: optimal partitioning with pruning. extra['candidates'][t] = size of the candidate set at time t."""
    ms = max(cost.min_size, 1) if min_size is None else max(min_size, cost.min_size)
    F = np.full(n + 1, np.inf)
    F[0] = -beta
    last = np.zeros(n + 1, dtype=int)
    R = np.array([0], dtype=int)
    cand_sizes = np.zeros(n + 1, dtype=int)
    evals = 0
    for t in range(ms, n + 1):
        if t - ms >= ms:
            R = np.append(R, t - ms)          # newly admissible last-change location
        elig = R[(t - R) >= ms]
        cand_sizes[t] = elig.size
        c = cost.cost(elig, t)
        evals += elig.size
        vals = F[elig] + c + beta
        j = int(np.argmin(vals))
        F[t], last[t] = vals[j], elig[j]
        # prune: keep s if F(s) + C(s, t) + K <= F(t); candidates not yet eligible are kept
        keep_elig = (F[elig] + c + K) <= F[t]
        R = np.concatenate([elig[keep_elig], R[(t - R) < ms]])
    cps = _backtrack(last, n)
    return Segmentation("pelt", cps, cost=float(F[n] + beta),
                        extra={"F": F, "beta": beta, "candidates": cand_sizes, "evaluations": evals})


def binary_segmentation(cost: SegmentCost, n: int, beta: float | None = None, n_cps: int | None = None,
                        min_size: int | None = None) -> Segmentation:
    """Greedy top-down splitting; stop when the best gain <= beta or ``n_cps`` change points are found."""
    ms = max(cost.min_size, 1) if min_size is None else max(min_size, cost.min_size)
    segs = [(0, n)]
    cps, gains = [], []

    def best_split(a, b):
        if b - a < 2 * ms:
            return None
        s = np.arange(a + ms, b - ms + 1)
        total = float(np.atleast_1d(cost.cost(np.array([a]), b))[0])
        left = np.array([float(np.atleast_1d(cost.cost(np.array([a]), int(k)))[0]) for k in s])
        right = np.asarray(cost.cost(s, b), dtype=float)
        g = total - left - right
        j = int(np.argmax(g))
        return float(g[j]), int(s[j])

    cache = {}
    while True:
        best = None
        for seg in segs:
            if seg not in cache:
                cache[seg] = best_split(*seg)
            r = cache[seg]
            if r is not None and (best is None or r[0] > best[0]):
                best = (r[0], r[1], seg)
        if best is None:
            break
        g, s, seg = best
        if n_cps is not None:
            if len(cps) >= n_cps:
                break
        elif g <= (beta if beta is not None else 0.0):
            break
        cps.append(s)
        gains.append(g)
        segs.remove(seg)
        segs += [(seg[0], s), (s, seg[1])]
    order = np.argsort(cps)
    return Segmentation("binary_segmentation", np.asarray(sorted(cps), dtype=int),
                        extra={"discovery_order": cps, "gains": gains, "sorted_order": order.tolist()})


def segment_neighbourhood(cost: SegmentCost, n: int, k_max: int, min_size: int | None = None) -> dict:
    """Optimal segmentations with exactly k changes for k = 0..k_max. Returns costs[k] and changepoints[k]."""
    ms = max(cost.min_size, 1) if min_size is None else max(min_size, cost.min_size)
    INF = np.inf
    D = np.full((k_max + 1, n + 1), INF)
    arg = np.zeros((k_max + 1, n + 1), dtype=int)
    for t in range(ms, n + 1):
        D[0, t] = float(np.atleast_1d(cost.cost(np.array([0]), t))[0])
    for k in range(1, k_max + 1):
        for t in range((k + 1) * ms, n + 1):
            s = np.arange(k * ms, t - ms + 1)
            vals = D[k - 1, s] + cost.cost(s, t)
            j = int(np.argmin(vals))
            D[k, t], arg[k, t] = vals[j], s[j]
    costs, cps_all = [], []
    for k in range(k_max + 1):
        costs.append(float(D[k, n]))
        cps, t = [], n
        for kk in range(k, 0, -1):
            t = int(arg[kk, t])
            cps.append(t)
        cps_all.append(np.asarray(sorted(cps), dtype=int))
    return {"costs": np.asarray(costs), "changepoints": cps_all}
