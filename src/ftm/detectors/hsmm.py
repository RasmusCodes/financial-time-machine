"""Hidden semi-Markov model (explicit-duration HMM) with Gaussian emissions.

Why semi-Markov
---------------
In an HMM the time spent in a state is geometric: P(d) = (1 - a_kk) a_kk^(d - 1), so the most likely regime length
is always one step and the chance that a regime ends does not depend on its age. Financial regimes (credit cycles,
volatility regimes, a company's growth phase) look nothing like that. An HSMM draws an explicit duration d from
p_k(d) when it enters state k, emits d observations, then jumps to j != k with probability A[k, j].

Forward-backward (Yu 2010; Rabiner 1989 sec. VI), all in logs, segments [s, e] inclusive
---------------------------------------------------------------------------------------
E_k(s, e) = sum_{u=s}^{e} log b_k(x_u)                    (cumulative sums, O(1))
eps_t(k)  = log P(x_0:t-1, a segment of k starts at t),   eps_0(k) = log pi_k
alpha_e(k)= log P(x_0:e, a segment of k ends at e)
          = logsum_{d=1}^{min(D, e+1)} [ eps_{e-d+1}(k) + log p_k(d) + E_k(e-d+1, e) ]
eps_{e+1}(k) = logsum_j [ alpha_e(j) + log A[j, k] ]
The last segment is right-censored: it lasted at least d steps, probability S_k(d) = P(D_k >= d), so
log P(x) = logsum_{k, d} [ eps_{T-d}(k) + log S_k(d) + E_k(T-d, T-1) ].

The backward pass mirrors this; the posterior of a whole segment (k, s, e) is
exp(eps_s(k) + log p_k(e - s + 1) + E_k(s, e) + beta_e(k) - log P(x)), from which state probabilities,
change-point probabilities, expected durations and transitions follow. Cost O(T K D) per pass.

Check against HMMs: with p_k(d) = (1 - a_kk) a_kk^(d - 1), A[j, k] = a_jk / (1 - a_jj) and D >= T, the HSMM is the
HMM, and the tests reproduce hmmlearn's log-likelihood and state posteriors to machine precision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln

from ..core.numerics import LOG_2PI, logsumexp


@dataclass
class HSMMPosterior:
    loglik: float
    gamma: np.ndarray          # (T, K) state probabilities
    cp_prob: np.ndarray        # (T,) P(a new segment starts at t); cp_prob[0] = 1
    eta: np.ndarray            # (K, D) expected number of completed segments of each duration
    xi: np.ndarray             # (K, K) expected transitions
    init_prob: np.ndarray      # (K,)
    loglik_backward: float


def _logsumexp_cols(a):
    return logsumexp(a, axis=0)


class GaussianHSMM:
    def __init__(self, means, variances, trans, init, dur_pmf):
        self.means = np.asarray(means, dtype=float)
        self.variances = np.asarray(variances, dtype=float)
        self.K = self.means.size
        self.trans = np.asarray(trans, dtype=float)
        self.init = np.asarray(init, dtype=float)
        self.dur_pmf = np.asarray(dur_pmf, dtype=float)
        self.D = self.dur_pmf.shape[1]

    # ------------------------------------------------------------------ construction helpers
    @classmethod
    def from_hmm(cls, startprob, transmat, means, variances, D: int):
        """The HSMM that is exactly equivalent to an HMM (geometric durations, D must be >= T)."""
        P = np.asarray(transmat, dtype=float)
        K = P.shape[0]
        d = np.arange(1, D + 1)
        pmf = np.stack([(1 - P[k, k]) * P[k, k] ** (d - 1) for k in range(K)])
        A = P.copy()
        np.fill_diagonal(A, 0.0)
        A = A / A.sum(axis=1, keepdims=True)
        return cls(means, variances, A, startprob, pmf)

    @staticmethod
    def negbin_pmf(mean: float, dispersion: float, D: int) -> np.ndarray:
        """Durations 1 + NB(r, p) with E = mean, truncated at D and renormalised."""
        r = float(dispersion)
        m = max(mean - 1.0, 1e-9)
        p = r / (r + m)
        k = np.arange(D)
        lp = gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(p) + k * np.log1p(-p)
        w = np.exp(lp - lp.max())
        return w / w.sum()

    # ------------------------------------------------------------------ core
    def _log_emission(self, x):
        x = np.asarray(x, dtype=float)
        return -0.5 * (LOG_2PI + np.log(self.variances)[None, :]
                       + (x[:, None] - self.means[None, :]) ** 2 / self.variances[None, :])

    def _logs(self):
        with np.errstate(divide="ignore"):
            log_p = np.log(self.dur_pmf)                                     # (K, D), column d-1
            surv = 1.0 - np.concatenate([np.zeros((self.K, 1)), np.cumsum(self.dur_pmf, axis=1)[:, :-1]], axis=1)
            log_S = np.log(np.clip(surv, 0.0, None))
            log_A = np.log(self.trans)
            log_pi = np.log(self.init)
        if self.K > 1:
            np.fill_diagonal(log_A, -np.inf)
        return log_p, log_S, log_A, log_pi

    def forward_backward(self, x) -> HSMMPosterior:
        x = np.asarray(x, dtype=float)
        T, K, D = x.size, self.K, self.D
        lb = self._log_emission(x)
        cs = np.vstack([np.zeros((1, K)), np.cumsum(lb, axis=0)])
        log_p, log_S, log_A, log_pi = self._logs()
        eps = np.full((T + 1, K), -np.inf)
        eps[0] = log_pi
        alpha = np.full((T, K), -np.inf)
        for e in range(T):
            d = np.arange(1, min(D, e + 1) + 1)
            s = e - d + 1
            vals = eps[s] + log_p[:, d - 1].T + (cs[e + 1][None, :] - cs[s])
            alpha[e] = _logsumexp_cols(vals)
            eps[e + 1] = _logsumexp_cols(alpha[e][:, None] + log_A)
        d = np.arange(1, min(D, T) + 1)
        s = T - d
        fin = eps[s] + log_S[:, d - 1].T + (cs[T][None, :] - cs[s])
        loglik = logsumexp(fin)
        # backward
        bstar = np.full((T + 1, K), -np.inf)
        beta = np.full((T, K), -np.inf)
        for t in range(T - 1, -1, -1):
            parts = []
            dmax_c = min(D, T - 1 - t)
            if dmax_c >= 1:
                dd = np.arange(1, dmax_c + 1)
                e = t + dd - 1
                parts.append(log_p[:, dd - 1].T + (cs[e + 1] - cs[t][None, :]) + beta[e])
            if T - t <= D:
                parts.append((log_S[:, T - t - 1] + cs[T] - cs[t])[None, :])
            bstar[t] = _logsumexp_cols(np.vstack(parts))
            if t >= 1:
                beta[t - 1] = logsumexp(log_A + bstar[t][None, :], axis=1)
        loglik_b = logsumexp(log_pi + bstar[0])
        # segment posteriors -> occupancy, durations, change points
        occ = np.zeros((T + 1, K))
        eta = np.zeros((K, D))
        for e in range(T - 1):
            dd = np.arange(1, min(D, e + 1) + 1)
            s = e - dd + 1
            lw = eps[s] + log_p[:, dd - 1].T + (cs[e + 1][None, :] - cs[s]) + beta[e][None, :] - loglik
            w = np.exp(lw)                                                    # (len(dd), K)
            eta[:, dd - 1] += w.T
            np.add.at(occ, s, w)
            occ[e + 1] -= w.sum(axis=0)
        lw = fin - loglik                                                     # censored final segments
        w = np.exp(lw)
        np.add.at(occ, T - d, w)
        occ[T] -= w.sum(axis=0)
        gamma = np.cumsum(occ, axis=0)[:T]
        seg_end = np.exp(logsumexp(alpha[:T - 1] + beta[:T - 1], axis=1) - loglik) if T > 1 else np.zeros(0)
        cp = np.concatenate([[1.0], seg_end])
        xi = np.zeros((K, K))
        for e in range(T - 1):
            xi += np.exp(alpha[e][:, None] + log_A + bstar[e + 1][None, :] - loglik)
        init_prob = np.exp(log_pi + bstar[0] - loglik)
        return HSMMPosterior(loglik=float(loglik), gamma=gamma, cp_prob=cp, eta=eta, xi=xi, init_prob=init_prob,
                             loglik_backward=float(loglik_b))

    def loglik(self, x) -> float:
        return self.forward_backward(x).loglik

    def viterbi(self, x):
        """Most probable segmentation: returns (states (T,), list of (start, end_inclusive, state))."""
        x = np.asarray(x, dtype=float)
        T, K, D = x.size, self.K, self.D
        lb = self._log_emission(x)
        cs = np.vstack([np.zeros((1, K)), np.cumsum(lb, axis=0)])
        log_p, log_S, log_A, log_pi = self._logs()
        eps = np.full((T + 1, K), -np.inf)
        eps[0] = log_pi
        back_j = np.zeros((T + 1, K), dtype=int)
        vmax = np.full((T, K), -np.inf)
        back_d = np.zeros((T, K), dtype=int)
        for e in range(T):
            d = np.arange(1, min(D, e + 1) + 1)
            s = e - d + 1
            vals = eps[s] + log_p[:, d - 1].T + (cs[e + 1][None, :] - cs[s])
            j = np.argmax(vals, axis=0)
            vmax[e] = vals[j, np.arange(K)]
            back_d[e] = d[j]
            cand = vmax[e][:, None] + log_A
            back_j[e + 1] = np.argmax(cand, axis=0)
            eps[e + 1] = cand[back_j[e + 1], np.arange(K)]
        d = np.arange(1, min(D, T) + 1)
        s = T - d
        fin = eps[s] + log_S[:, d - 1].T + (cs[T][None, :] - cs[s])
        i, k = np.unravel_index(int(np.argmax(fin)), fin.shape)
        segs = []
        start, end, state = int(T - d[i]), T - 1, int(k)
        while True:
            segs.append((start, end, state))
            if start == 0:
                break
            prev_state = int(back_j[start, state])
            prev_end = start - 1
            prev_d = int(back_d[prev_end, prev_state])
            start, end, state = prev_end - prev_d + 1, prev_end, prev_state
        segs = segs[::-1]
        states = np.empty(T, dtype=int)
        for a, b, st in segs:
            states[a:b + 1] = st
        return states, segs

    def fit(self, x, n_iter: int = 100, tol: float = 1e-6, duration: str = "nonparametric", min_var: float = 1e-8,
            smooth: float = 1e-6, fix_trans: bool = False) -> list[float]:
        """Expectation-maximisation. ``duration``: 'nonparametric' (free pmf) or 'negbin' (moment-matched)."""
        x = np.asarray(x, dtype=float)
        hist = []
        prev = -np.inf
        for _ in range(n_iter):
            post = self.forward_backward(x)
            hist.append(post.loglik)
            g = post.gamma
            w = g.sum(axis=0) + 1e-300
            self.means = (g * x[:, None]).sum(axis=0) / w
            self.variances = np.maximum((g * (x[:, None] - self.means) ** 2).sum(axis=0) / w, min_var)
            if not fix_trans and self.K > 2:
                xi = post.xi.copy()
                np.fill_diagonal(xi, 0.0)
                self.trans = (xi + 1e-12) / (xi + 1e-12).sum(axis=1, keepdims=True)
                np.fill_diagonal(self.trans, 0.0)
                self.trans /= self.trans.sum(axis=1, keepdims=True)
            self.init = np.clip(post.init_prob, 1e-12, None)
            self.init /= self.init.sum()
            eta = post.eta + smooth
            if duration == "nonparametric":
                self.dur_pmf = eta / eta.sum(axis=1, keepdims=True)
            elif duration == "negbin":
                d = np.arange(1, self.D + 1)
                new = []
                for k in range(self.K):
                    pk = eta[k] / eta[k].sum()
                    m = float(np.sum(d * pk))
                    v = float(np.sum((d - m) ** 2 * pk))
                    r = (m - 1.0) ** 2 / max(v - (m - 1.0), 1e-6) if v > m - 1.0 else 1e3
                    new.append(self.negbin_pmf(m, max(r, 1e-2), self.D))
                self.dur_pmf = np.stack(new)
            else:
                raise ValueError(duration)
            if abs(post.loglik - prev) < tol * max(1.0, abs(prev)):
                break
            prev = post.loglik
        return hist

    def sample(self, T: int, rng=None):
        rng = np.random.default_rng(rng)
        states = np.empty(T, dtype=int)
        k = rng.choice(self.K, p=self.init / self.init.sum())
        t = 0
        cps = []
        while t < T:
            pmf = self.dur_pmf[k] / self.dur_pmf[k].sum()
            d = rng.choice(self.D, p=pmf) + 1
            states[t:t + d] = k
            t += d
            if t < T:
                cps.append(t)
            k = rng.choice(self.K, p=self.trans[k]) if self.K > 1 else k
        x = rng.normal(self.means[states], np.sqrt(self.variances[states]))
        return x, states, np.asarray(cps, dtype=int)

    def describe(self) -> dict:
        d = np.arange(1, self.D + 1)
        pmf = self.dur_pmf / self.dur_pmf.sum(axis=1, keepdims=True)
        return {"means": self.means.tolist(), "variances": self.variances.tolist(), "trans": self.trans.tolist(),
                "init": self.init.tolist(), "mean_duration": (pmf @ d).tolist(), "D": int(self.D)}
