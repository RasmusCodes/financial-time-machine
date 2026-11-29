"""Bayesian Online Change-Point Detection (Adams & MacKay 2007), written out explicitly.

Run length
----------
r_t is the number of observations *before* x_t that belong to x_t's regime. r_t = 0 means x_t opens a new
regime (a change point at t). The algorithm keeps the filtering distribution P(r_t = r | x_1..x_t).

Recursion (derivation in docs/tutorial/04_bocpd.md)
--------------------------------------------------
    P(r_t, x_1:t) = p(x_t | r_t, x_(r_t)) * sum_{r_{t-1}} P(r_t | r_{t-1}) P(r_{t-1}, x_1:t-1)

with the transition  r_t = r_{t-1} + 1  w.p. 1 - H(r_{t-1} + 1)   (the regime continues)
                     r_t = 0            w.p.     H(r_{t-1} + 1)   (it ends after r_{t-1} + 1 observations)

and x_(r) the last r observations. Under a new regime (r_t = 0) the predictive is the prior predictive.

Two quantities fall out at no extra cost:
* the one-step predictive density p(x_t | x_1:t-1) = sum_r P(r_t = r, x_1:t) / P(x_1:t-1), whose logs add up to
  the model evidence (used to choose the hazard and prior on a training window);
* fixed-lag smoothing: P(regime started at s | x_1..x_t) = P(r_t = t - s | x_1:t).

Note on indexing. Adams & MacKay evaluate x_t under r_{t-1} *before* the transition, so in their indexing
P(r_t = 0 | x_1:t) equals the hazard H for a constant hazard - it carries no information. With the indexing used
here, r_t = 0 is evaluated under the prior predictive and P(r_t = 0 | x_1:t) does respond to the data; the
probability that a change happened within the last w steps, P(r_t < w | x_1:t), is the alarm statistic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.numerics import logsumexp
from .base import OnlineResult
from .hazards import ConstantHazard
from .models import ConjugateModel


@dataclass
class BOCPDStep:
    """What the filter knows after observing x_t."""

    t: int
    run_lengths: np.ndarray
    posterior: np.ndarray
    log_pred: float
    pred_mean: float
    pred_var: float
    pruned_mass: float


@dataclass
class BOCPDResult:
    T: int
    rl_posterior: np.ndarray          # (T, store_max + 1); last column = P(r_t >= store_max)
    cp_prob: np.ndarray               # P(r_t = 0 | x_1:t)
    recent_prob: np.ndarray           # P(r_t < window | x_1:t)
    window: int
    map_rl: np.ndarray
    mean_rl: np.ndarray
    log_pred: np.ndarray              # log p(x_t | x_1:t-1)
    pred_mean: np.ndarray             # one-step-ahead predictive mean of x_t (made before x_t is seen)
    pred_var: np.ndarray
    params: dict = field(default_factory=dict)   # run-averaged posterior segment parameters after x_t
    alarms: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    locations: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    pruned_mass: np.ndarray | None = None
    n_runs: np.ndarray | None = None
    threshold: float = float("nan")

    @property
    def log_evidence(self) -> float:
        return float(np.sum(self.log_pred))

    def lagged_cp_prob(self, lag: int) -> np.ndarray:
        """P(a regime started at s | x_1..x_{s+lag}) for every s (NaN where s + lag >= T)."""
        if lag >= self.rl_posterior.shape[1] - 1:
            raise ValueError("lag must be smaller than store_max")
        out = np.full(self.T, np.nan)
        out[: self.T - lag] = self.rl_posterior[lag:, lag]
        return out

    def as_online_result(self, name: str = "bocpd") -> OnlineResult:
        return OnlineResult(name=name, statistic=self.recent_prob, threshold=self.threshold, alarms=self.alarms,
                            locations=self.locations,
                            extra={"cp_prob": self.cp_prob, "map_rl": self.map_rl, "window": self.window})


class BOCPD:
    """Streaming BOCPD filter. Call :meth:`update` once per observation."""

    def __init__(self, model: ConjugateModel, hazard=None, prune_threshold: float = 1e-10,
                 max_runs: int | None = None):
        self.model = model
        self.hazard = hazard if hazard is not None else ConstantHazard(100.0)
        self.prune_threshold = float(prune_threshold)
        self.max_runs = max_runs
        self.reset()

    def reset(self):
        self.t = 0
        self.rl = np.zeros(0, dtype=int)
        self.logpost = np.zeros(0)
        self.stats = None
        self._prior = self.model.prior()

    def _predictive_moments(self):
        """Mixture moments of the next observation, before it is seen."""
        pm, pv = self.model.moments(self._prior)
        if np.ndim(pm) > 1 or np.ndim(pv) > 1:
            return float("nan"), float("nan")
        if self.t == 0:
            return float(pm[0]), float(pv[0])
        post = np.exp(self.logpost)
        log_h, log_1mh = self.hazard.log_h(self.rl + 1)
        w_new = float(np.sum(post * np.exp(log_h)))
        w = post * np.exp(log_1mh)
        m, v = self.model.moments(self.stats)
        means = np.concatenate([[pm[0]], m])
        vars_ = np.concatenate([[pv[0]], v])
        ws = np.concatenate([[w_new], w])
        if not np.all(np.isfinite(vars_)):
            return float(np.sum(ws * means)), float("inf")
        mean = float(np.sum(ws * means))
        var = float(np.sum(ws * (vars_ + means ** 2)) - mean ** 2)
        return mean, max(var, 0.0)

    def update(self, x) -> BOCPDStep:
        pred_mean, pred_var = self._predictive_moments()
        lp_new = float(self.model.logpred(self._prior, x)[0])
        if self.t == 0:
            new_log = np.array([lp_new])
            new_rl = np.array([0])
            new_stats = self.model.update(self._prior, x)
        else:
            log_h, log_1mh = self.hazard.log_h(self.rl + 1)     # regime currently has rl + 1 observations
            lp_cont = self.model.logpred(self.stats, x)
            log_growth = self.logpost + log_1mh + lp_cont
            log_cp = logsumexp(self.logpost + log_h) + lp_new
            new_log = np.concatenate([[log_cp], log_growth])
            new_rl = np.concatenate([[0], self.rl + 1])
            new_stats = self.model.concat(self.model.update(self._prior, x), self.model.update(self.stats, x))
        log_pred = logsumexp(new_log)                 # previous posterior is normalised -> p(x_t | x_1:t-1)
        logpost = new_log - log_pred
        # pruning: drop run lengths with negligible posterior mass
        if self.prune_threshold > 0:
            keep = logpost > np.log(self.prune_threshold)
        else:
            keep = np.ones(logpost.size, dtype=bool)
        keep[np.argmax(logpost)] = True
        if self.max_runs is not None and keep.sum() > self.max_runs:
            order = np.argsort(-logpost)
            keep = np.zeros_like(keep)
            keep[order[: self.max_runs]] = True
        pruned = 0.0
        if not keep.all():
            pruned = float(np.sum(np.exp(logpost[~keep])))
            idx = np.nonzero(keep)[0]
            logpost = logpost[idx]
            new_rl = new_rl[idx]
            new_stats = self.model.take(new_stats, idx)
            logpost = logpost - logsumexp(logpost)
        self.rl, self.logpost, self.stats = new_rl, logpost, new_stats
        self.t += 1
        return BOCPDStep(t=self.t - 1, run_lengths=new_rl.copy(), posterior=np.exp(logpost), log_pred=float(log_pred),
                         pred_mean=pred_mean, pred_var=pred_var, pruned_mass=pruned)

    def params_now(self) -> dict:
        """Run-length-averaged posterior means of the segment parameters."""
        post = np.exp(self.logpost)
        out = {}
        for k, v in self.model.params(self.stats).items():
            v = np.asarray(v, dtype=float)
            ok = np.isfinite(v)
            out[k] = float(np.sum(post[ok] * v[ok]) / max(np.sum(post[ok]), 1e-300)) if ok.any() else float("nan")
        return out


def bocpd(x, model: ConjugateModel, hazard=None, *, window: int = 5, threshold: float | None = None,
          burn_in: int | None = None, refractory: int | None = None, store_max: int | None = None,
          prune_threshold: float = 1e-10, max_runs: int | None = None, track_params: bool = True) -> BOCPDResult:
    """Run BOCPD over a whole series.

    x          (T,) scalars or (T, d) vectors (for the regression and Wishart models)
    window     alarm statistic is P(r_t < window | x_1:t): "the current regime is younger than ``window``"
    threshold  raise an alarm when that probability first reaches ``threshold`` (None: no alarms)
    burn_in    no alarms before this index (default 2 * window); early on every run length is short
    refractory minimum spacing between alarms (default ``window``)
    store_max  run lengths kept in the returned matrix (mass beyond is folded into the last column)
    """
    X = np.asarray(x, dtype=float)
    T = X.shape[0]
    store_max = int(min(T, 400) if store_max is None else store_max)
    burn_in = 2 * window if burn_in is None else int(burn_in)
    refractory = window if refractory is None else int(refractory)
    f = BOCPD(model, hazard, prune_threshold=prune_threshold, max_runs=max_runs)
    R = np.zeros((T, store_max + 1), dtype=np.float32)
    cp = np.zeros(T)
    recent = np.zeros(T)
    map_rl = np.zeros(T, dtype=int)
    mean_rl = np.zeros(T)
    log_pred = np.zeros(T)
    pmean = np.full(T, np.nan)
    pvar = np.full(T, np.nan)
    pruned = np.zeros(T)
    n_runs = np.zeros(T, dtype=int)
    params: dict[str, np.ndarray] = {}
    alarms, locs = [], []
    last_alarm = -10**12
    for t in range(T):
        step = f.update(X[t])
        rl, post = step.run_lengths, step.posterior
        inside = rl < store_max
        R[t, rl[inside]] = post[inside]
        R[t, store_max] += float(post[~inside].sum())
        cp[t] = float(post[rl == 0].sum())
        recent[t] = float(post[rl < window].sum())
        map_rl[t] = int(rl[np.argmax(post)])
        mean_rl[t] = float(np.sum(rl * post))
        log_pred[t] = step.log_pred
        pmean[t], pvar[t] = step.pred_mean, step.pred_var
        pruned[t] = step.pruned_mass
        n_runs[t] = rl.size
        if track_params:
            for k, v in f.params_now().items():
                params.setdefault(k, np.full(T, np.nan))[t] = v
        if threshold is not None and t >= burn_in and recent[t] >= threshold and t - last_alarm >= refractory:
            young = rl < window
            r_hat = int(rl[young][np.argmax(post[young])]) if young.any() else 0
            alarms.append(t)
            locs.append(t - r_hat)
            last_alarm = t
    return BOCPDResult(T=T, rl_posterior=R, cp_prob=cp, recent_prob=recent, window=int(window), map_rl=map_rl,
                       mean_rl=mean_rl, log_pred=log_pred, pred_mean=pmean, pred_var=pvar, params=params,
                       alarms=np.asarray(alarms, dtype=int), locations=np.asarray(locs, dtype=int),
                       pruned_mass=pruned, n_runs=n_runs,
                       threshold=float("nan") if threshold is None else float(threshold))


def select_hazard_by_evidence(x, model_factory, lams, **kw) -> tuple[float, dict]:
    """Type-II maximum likelihood for the expected regime length: the lambda with the largest log evidence.

    ``model_factory()`` must return a fresh model (fit its prior on the same training data). Returns the best
    lambda and the log evidence of every candidate - use it on a training window only.
    """
    ev = {}
    for lam in lams:
        res = bocpd(x, model_factory(), ConstantHazard(lam), track_params=False, store_max=2, **kw)
        ev[float(lam)] = res.log_evidence
    best = max(ev, key=ev.get)
    return best, ev
