"""Hazard functions: the prior probability that a regime ends after its current observation.

If L is the length of a regime, its hazard after ell observations is

    H(ell) = P(L = ell | L >= ell) = g(ell) / S(ell),    S(ell) = P(L >= ell).

A constant hazard H = 1/lambda is the memoryless (geometric) prior with mean regime length lambda. Any other
regime-length distribution gives a hazard that depends on how long the regime has lasted - the same idea that
separates hidden *semi*-Markov models from ordinary HMMs.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln


class ConstantHazard:
    """Geometric regime lengths with mean ``lam`` observations."""

    def __init__(self, lam: float):
        if lam <= 1:
            raise ValueError("expected regime length must exceed 1 observation")
        self.lam = float(lam)
        self.h = 1.0 / self.lam

    def log_h(self, ell):
        ell = np.asarray(ell)
        return np.full(ell.shape, np.log(self.h)), np.full(ell.shape, np.log1p(-self.h))

    def length_pmf(self, ell):
        ell = np.asarray(ell, dtype=float)
        return self.h * (1.0 - self.h) ** (ell - 1.0)

    def survival(self, ell):
        """P(L >= ell)."""
        ell = np.asarray(ell, dtype=float)
        return (1.0 - self.h) ** (ell - 1.0)

    def describe(self):
        return {"kind": "constant", "expected_length": self.lam, "h": self.h}


class DurationHazard:
    """Hazard implied by an arbitrary regime-length pmf g(1..D); beyond D the last hazard value is reused."""

    def __init__(self, pmf):
        g = np.asarray(pmf, dtype=float)
        g = g / g.sum()
        self.g = g
        S = 1.0 - np.concatenate([[0.0], np.cumsum(g)[:-1]])     # S(ell) = P(L >= ell), ell = 1..D
        self.S = np.maximum(S, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            h = np.where(self.S > 1e-300, g / self.S, 1.0)
        self.h = np.clip(h, 1e-12, 1.0 - 1e-12)

    @classmethod
    def negative_binomial(cls, mean: float, dispersion: float, max_len: int = 2000):
        """Regime length L = 1 + NB(r, p) with E[L] = mean; smaller ``dispersion`` (= r) -> more variable."""
        r = float(dispersion)
        m = max(float(mean) - 1.0, 1e-9)
        p = r / (r + m)
        k = np.arange(max_len)
        logpmf = gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(p) + k * np.log1p(-p)
        return cls(np.exp(logpmf))

    def _idx(self, ell):
        return np.clip(np.asarray(ell, dtype=int) - 1, 0, self.h.size - 1)

    def log_h(self, ell):
        h = self.h[self._idx(ell)]
        return np.log(h), np.log1p(-h)

    def length_pmf(self, ell):
        ell = np.asarray(ell, dtype=int)
        return np.where((ell >= 1) & (ell <= self.g.size), self.g[np.clip(ell - 1, 0, self.g.size - 1)], 0.0)

    def survival(self, ell):
        ell = np.asarray(ell, dtype=int)
        return np.where(ell <= self.S.size, self.S[np.clip(ell - 1, 0, self.S.size - 1)], 0.0)

    def describe(self):
        mean = float(np.sum(np.arange(1, self.g.size + 1) * self.g))
        return {"kind": "duration_pmf", "expected_length": mean, "max_length": int(self.g.size)}
