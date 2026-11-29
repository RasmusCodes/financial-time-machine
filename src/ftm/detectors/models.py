"""Conjugate observation models for Bayesian change-point detection.

A Bayesian change-point model needs, for every candidate segment, the *predictive* density of the next
observation given the observations already in that segment, p(x_t | x_{s:t-1}). With a conjugate prior this is
available in closed form and the posterior is summarised by a few sufficient statistics, which is what makes
BOCPD and Fearnhead's recursions exact and fast.

Every model stores its statistics as a dict of arrays whose leading axis indexes *runs* (candidate segments), so
one call evaluates the predictive density under all run lengths at once.

Models (x is the observation; all priors proper):

GaussianKnownVariance   x ~ N(mu, sigma2),   mu ~ N(m0, v0)                     -> predictive Normal
NormalInverseGamma      x ~ N(mu, s2),       mu|s2 ~ N(m0, s2/k0), s2 ~ IG(a0,b0) -> predictive Student-t
ZeroMeanNormalIG        x ~ N(m, s2) (m known), s2 ~ IG(a0, b0)                   -> predictive Student-t
PoissonGamma            x ~ Poisson(lam),    lam ~ Gamma(a0, rate b0)             -> predictive negative binomial
BayesianLinearRegression y = z'beta + e, e ~ N(0, s2), beta|s2 ~ N(m0, s2 V0), s2 ~ IG(a0, b0) -> Student-t
ZeroMeanInverseWishart  x ~ N_d(0, S),       S ~ IW(nu0, Psi0)                    -> multivariate Student-t
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from ..core.numerics import (LOG_2PI, mvt_logpdf, neg_binomial_logpmf, normal_logpdf, student_t_logpdf)


class ConjugateModel:
    """Base class. Subclasses implement ``prior``, ``logpred``, ``update`` and ``moments``."""

    name = "model"
    dim = 1  # length of one observation vector (1 for scalars)

    # -- run bookkeeping (generic over the dict-of-arrays representation) --------------------------------------
    def prior(self) -> dict:
        raise NotImplementedError

    @staticmethod
    def concat(a: dict, b: dict) -> dict:
        return {k: np.concatenate([a[k], b[k]], axis=0) for k in a}

    @staticmethod
    def take(stats: dict, idx) -> dict:
        return {k: v[idx] for k, v in stats.items()}

    @staticmethod
    def n_runs(stats: dict) -> int:
        return len(next(iter(stats.values())))

    # -- model-specific -------------------------------------------------------------------------------------
    def logpred(self, stats: dict, x) -> np.ndarray:
        """log p(x | statistics of each run), shape (R,)."""
        raise NotImplementedError

    def update(self, stats: dict, x) -> dict:
        """Posterior statistics after adding x to each run."""
        raise NotImplementedError

    def moments(self, stats: dict) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance of the predictive distribution of the next observation for each run."""
        raise NotImplementedError

    def params(self, stats: dict) -> dict:
        """Posterior means of the segment parameters for each run (for plotting regimes)."""
        m, v = self.moments(stats)
        return {"mean": m, "pred_var": v}

    def log_marginal(self, data) -> float:
        """log p(x_1..x_n) of one segment, by the chain rule of predictive densities (exact for conjugate models)."""
        st = self.prior()
        total = 0.0
        for x in data:
            total += float(self.logpred(st, x)[0])
            st = self.update(st, x)
        return total

    def describe(self) -> dict:
        return {"name": self.name}


class GaussianKnownVariance(ConjugateModel):
    """Unknown mean, known noise variance. Posterior of mu after n points: precision 1/v0 + n/sigma2."""

    name = "gaussian_known_variance"

    def __init__(self, m0: float = 0.0, v0: float = 1.0, sigma2: float = 1.0):
        self.m0, self.v0, self.sigma2 = float(m0), float(v0), float(sigma2)

    def prior(self):
        return {"m": np.array([self.m0]), "v": np.array([self.v0])}

    def logpred(self, s, x):
        return normal_logpdf(float(x), s["m"], s["v"] + self.sigma2)

    def update(self, s, x):
        v_new = 1.0 / (1.0 / s["v"] + 1.0 / self.sigma2)
        m_new = v_new * (s["m"] / s["v"] + float(x) / self.sigma2)
        return {"m": m_new, "v": v_new}

    def moments(self, s):
        return s["m"].copy(), s["v"] + self.sigma2

    def params(self, s):
        return {"mean": s["m"].copy(), "var": np.full_like(s["m"], self.sigma2)}

    def describe(self):
        return {"name": self.name, "m0": self.m0, "v0": self.v0, "sigma2": self.sigma2}


class NormalInverseGamma(ConjugateModel):
    """Unknown mean and variance (Normal-Inverse-Gamma prior). The workhorse for level shifts with unknown noise.

    Update for one observation x (Murphy 2007, eqs. 85-89 with n = 1):
        kappa' = kappa + 1
        mu'    = (kappa mu + x) / (kappa + 1)
        alpha' = alpha + 1/2
        beta'  = beta + kappa (x - mu)^2 / (2 (kappa + 1))
    Predictive: Student-t with 2 alpha d.o.f., location mu, squared scale beta (kappa + 1) / (alpha kappa).
    """

    name = "normal_inverse_gamma"

    def __init__(self, mu0: float = 0.0, kappa0: float = 1.0, alpha0: float = 1.0, beta0: float = 1.0):
        self.mu0, self.kappa0, self.alpha0, self.beta0 = float(mu0), float(kappa0), float(alpha0), float(beta0)

    @classmethod
    def from_data(cls, x, kappa0: float = 0.1, alpha0: float = 2.0, scale: float | None = None):
        """Weakly-informative prior centred on a training sample: E[s2] = scale^2, prior mean = sample mean."""
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        s = float(np.std(x)) if scale is None else float(scale)
        s = s if s > 0 else 1.0
        # E[s2] = beta / (alpha - 1) for alpha > 1
        return cls(mu0=float(np.mean(x)), kappa0=kappa0, alpha0=alpha0, beta0=s * s * (alpha0 - 1.0))

    def prior(self):
        return {"mu": np.array([self.mu0]), "kappa": np.array([self.kappa0]),
                "alpha": np.array([self.alpha0]), "beta": np.array([self.beta0])}

    def logpred(self, s, x):
        scale2 = s["beta"] * (s["kappa"] + 1.0) / (s["alpha"] * s["kappa"])
        return student_t_logpdf(float(x), 2.0 * s["alpha"], s["mu"], scale2)

    def update(self, s, x):
        x = float(x)
        k1 = s["kappa"] + 1.0
        return {"mu": (s["kappa"] * s["mu"] + x) / k1, "kappa": k1, "alpha": s["alpha"] + 0.5,
                "beta": s["beta"] + s["kappa"] * (x - s["mu"]) ** 2 / (2.0 * k1)}

    def moments(self, s):
        a = s["alpha"]
        var = np.where(a > 1.0, s["beta"] * (s["kappa"] + 1.0) / (s["kappa"] * np.maximum(a - 1.0, 1e-12)), np.inf)
        return s["mu"].copy(), var

    def params(self, s):
        a = s["alpha"]
        return {"mean": s["mu"].copy(), "var": np.where(a > 1.0, s["beta"] / np.maximum(a - 1.0, 1e-12), np.nan)}

    def describe(self):
        return {"name": self.name, "mu0": self.mu0, "kappa0": self.kappa0, "alpha0": self.alpha0, "beta0": self.beta0}


class ZeroMeanNormalIG(ConjugateModel):
    """Variance changes with a known mean (0 for returns). x ~ N(m, s2), s2 ~ IG(alpha, beta).

    Update: alpha' = alpha + 1/2, beta' = beta + (x - m)^2 / 2.   Predictive: t_{2 alpha}(m, beta / alpha).
    """

    name = "zero_mean_normal_ig"

    def __init__(self, alpha0: float = 1.0, beta0: float = 1.0, mean: float = 0.0):
        self.alpha0, self.beta0, self.mean = float(alpha0), float(beta0), float(mean)

    @classmethod
    def from_data(cls, x, alpha0: float = 2.0, mean: float = 0.0):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        v = float(np.mean((x - mean) ** 2)) if x.size else 1.0
        return cls(alpha0=alpha0, beta0=max(v, 1e-12) * (alpha0 - 1.0), mean=mean)

    def prior(self):
        return {"alpha": np.array([self.alpha0]), "beta": np.array([self.beta0])}

    def logpred(self, s, x):
        return student_t_logpdf(float(x), 2.0 * s["alpha"], self.mean, s["beta"] / s["alpha"])

    def update(self, s, x):
        return {"alpha": s["alpha"] + 0.5, "beta": s["beta"] + 0.5 * (float(x) - self.mean) ** 2}

    def moments(self, s):
        a = s["alpha"]
        var = np.where(a > 1.0, s["beta"] / np.maximum(a - 1.0, 1e-12), np.inf)
        return np.full_like(a, self.mean), var

    def params(self, s):
        a = s["alpha"]
        return {"var": np.where(a > 1.0, s["beta"] / np.maximum(a - 1.0, 1e-12), np.nan)}

    def describe(self):
        return {"name": self.name, "alpha0": self.alpha0, "beta0": self.beta0, "mean": self.mean}


class PoissonGamma(ConjugateModel):
    """Counts (e.g. number of shipments or filings per period). lambda ~ Gamma(shape alpha, rate beta)."""

    name = "poisson_gamma"

    def __init__(self, alpha0: float = 1.0, beta0: float = 1.0):
        self.alpha0, self.beta0 = float(alpha0), float(beta0)

    def prior(self):
        return {"alpha": np.array([self.alpha0]), "beta": np.array([self.beta0])}

    def logpred(self, s, x):
        return neg_binomial_logpmf(float(x), s["alpha"], s["beta"])

    def update(self, s, x):
        return {"alpha": s["alpha"] + float(x), "beta": s["beta"] + 1.0}

    def moments(self, s):
        m = s["alpha"] / s["beta"]
        return m, m * (1.0 + 1.0 / s["beta"])

    def params(self, s):
        return {"rate": s["alpha"] / s["beta"]}

    def describe(self):
        return {"name": self.name, "alpha0": self.alpha0, "beta0": self.beta0}


class BayesianLinearRegression(ConjugateModel):
    """Changes in a *relationship*: y = z' beta + e with a Normal-Inverse-Gamma prior on (beta, s2).

    An observation is the vector (y, z_1, ..., z_p). With V the posterior covariance of beta divided by s2,
    adding one observation is a recursive-least-squares step:
        q      = 1 + z' V z                  (predictive variance factor)
        k      = V z / q                     (gain)
        e      = y - z' m                    (one-step prediction error)
        m'     = m + k e,   V' = V - k z' V,   alpha' = alpha + 1/2,   beta' = beta + e^2 / (2 q)
    Predictive: y ~ t_{2 alpha}(z' m, (beta / alpha) q).
    """

    name = "bayesian_linear_regression"

    def __init__(self, m0, V0, alpha0: float = 1.0, beta0: float = 1.0):
        self.m0 = np.asarray(m0, dtype=float).reshape(-1)
        self.p = self.m0.size
        V0 = np.asarray(V0, dtype=float)
        self.V0 = V0 * np.eye(self.p) if V0.ndim == 0 else V0.reshape(self.p, self.p)
        self.alpha0, self.beta0 = float(alpha0), float(beta0)
        self.dim = self.p + 1

    def prior(self):
        return {"m": self.m0[None, :].copy(), "V": self.V0[None, :, :].copy(),
                "alpha": np.array([self.alpha0]), "beta": np.array([self.beta0])}

    def _split(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        return obs[0], obs[1:]

    def logpred(self, s, obs):
        y, z = self._split(obs)
        q = 1.0 + np.einsum("i,rij,j->r", z, s["V"], z)
        return student_t_logpdf(y, 2.0 * s["alpha"], s["m"] @ z, s["beta"] / s["alpha"] * q)

    def update(self, s, obs):
        y, z = self._split(obs)
        Vz = s["V"] @ z                                   # (R, p)
        q = 1.0 + Vz @ z                                  # (R,)
        k = Vz / q[:, None]
        e = y - s["m"] @ z
        return {"m": s["m"] + k * e[:, None], "V": s["V"] - k[:, :, None] * Vz[:, None, :],
                "alpha": s["alpha"] + 0.5, "beta": s["beta"] + 0.5 * e ** 2 / q}

    def moments(self, s):
        # Without the next regressors the predictive is undefined; report the coefficient means instead.
        a = s["alpha"]
        noise = np.where(a > 1.0, s["beta"] / np.maximum(a - 1.0, 1e-12), np.inf)
        return s["m"][:, 0].copy(), noise

    def params(self, s):
        a = s["alpha"]
        out = {f"beta_{i}": s["m"][:, i].copy() for i in range(self.p)}
        out["noise_var"] = np.where(a > 1.0, s["beta"] / np.maximum(a - 1.0, 1e-12), np.nan)
        return out

    def describe(self):
        return {"name": self.name, "m0": self.m0.tolist(), "V0": self.V0.tolist(), "alpha0": self.alpha0,
                "beta0": self.beta0}


class ZeroMeanInverseWishart(ConjugateModel):
    """Covariance (and therefore correlation) changes of a d-vector with known zero mean.

    x ~ N_d(0, S), S ~ IW(nu, Psi). Update: nu' = nu + 1, Psi' = Psi + x x'.
    Predictive: multivariate t with nu - d + 1 d.o.f. and scale Psi / (nu - d + 1).
    Posterior mean of S: Psi / (nu - d - 1) for nu > d + 1.
    """

    name = "zero_mean_inverse_wishart"

    def __init__(self, nu0: float, Psi0):
        self.Psi0 = np.asarray(Psi0, dtype=float)
        self.d = self.Psi0.shape[0]
        self.dim = self.d
        self.nu0 = float(nu0)
        if self.nu0 <= self.d - 1:
            raise ValueError("nu0 must exceed d - 1")

    @classmethod
    def from_data(cls, X, nu0: float | None = None):
        X = np.asarray(X, dtype=float)
        X = X[np.all(np.isfinite(X), axis=1)]
        d = X.shape[1]
        nu0 = float(d + 3) if nu0 is None else float(nu0)
        S = X.T @ X / max(len(X), 1)
        return cls(nu0=nu0, Psi0=S * (nu0 - d - 1.0))

    def prior(self):
        return {"nu": np.array([self.nu0]), "Psi": self.Psi0[None, :, :].copy()}

    def logpred(self, s, x):
        x = np.asarray(x, dtype=float).reshape(-1)
        df = s["nu"] - self.d + 1.0
        return mvt_logpdf(x, df, s["Psi"] / df[:, None, None])

    def update(self, s, x):
        x = np.asarray(x, dtype=float).reshape(-1)
        return {"nu": s["nu"] + 1.0, "Psi": s["Psi"] + np.outer(x, x)[None, :, :]}

    def moments(self, s):
        denom = np.maximum(s["nu"] - self.d - 1.0, 1e-12)
        cov = s["Psi"] / denom[:, None, None]
        return np.zeros((len(denom), self.d)), cov

    def params(self, s):
        _, cov = self.moments(s)
        sd = np.sqrt(np.maximum(np.einsum("rii->ri", cov), 1e-300))
        corr = cov / (sd[:, :, None] * sd[:, None, :])
        out = {"var_0": cov[:, 0, 0]}
        if self.d >= 2:
            out["var_1"] = cov[:, 1, 1]
            out["corr_01"] = corr[:, 0, 1]
        return out

    def describe(self):
        return {"name": self.name, "nu0": self.nu0, "Psi0": self.Psi0.tolist()}


def segment_log_marginal_nig(n, s1, s2, mu0, kappa0, alpha0, beta0):
    """Closed-form log marginal likelihood of a segment under the Normal-Inverse-Gamma model.

    With n points, sum s1 and sum of squares s2 (vectorised):
        kappa_n = kappa0 + n,  alpha_n = alpha0 + n/2,  xbar = s1/n
        beta_n  = beta0 + (s2 - n xbar^2)/2 + kappa0 n (xbar - mu0)^2 / (2 kappa_n)
        log p   = lgamma(alpha_n) - lgamma(alpha0) + alpha0 log beta0 - alpha_n log beta_n
                  + 0.5 log(kappa0 / kappa_n) - (n/2) log(2 pi)
    """
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        xbar = np.where(n > 0, s1 / np.maximum(n, 1.0), 0.0)
        ss = np.maximum(s2 - n * xbar ** 2, 0.0)
    kn = kappa0 + n
    an = alpha0 + 0.5 * n
    bn = beta0 + 0.5 * ss + kappa0 * n * (xbar - mu0) ** 2 / (2.0 * kn)
    return (gammaln(an) - gammaln(alpha0) + alpha0 * np.log(beta0) - an * np.log(bn)
            + 0.5 * np.log(kappa0 / kn) - 0.5 * n * LOG_2PI)


def segment_log_marginal_zero_mean(n, q, alpha0, beta0):
    """Closed-form log marginal likelihood for the known-mean variance model; q = sum (x - m)^2."""
    n = np.asarray(n, dtype=float)
    an = alpha0 + 0.5 * n
    bn = beta0 + 0.5 * q
    return gammaln(an) - gammaln(alpha0) + alpha0 * np.log(beta0) - an * np.log(bn) - 0.5 * n * LOG_2PI


def segment_log_marginal_known_var(n, s1, s2, m0, v0, sigma2):
    """Closed-form log marginal likelihood for the known-variance mean model (vectorised over segments).

    y ~ N(m0 1, sigma2 I + v0 11'). With the matrix-determinant lemma and Sherman-Morrison:
        log|S| = n log sigma2 + log(1 + n v0 / sigma2)
        y' S^-1 y (centred at m0) = [sum (y-m0)^2 - v0 (sum (y-m0))^2 / (sigma2 + n v0)] / sigma2
    """
    n = np.asarray(n, dtype=float)
    c1 = s1 - n * m0                       # sum (y - m0)
    c2 = s2 - 2.0 * m0 * s1 + n * m0 ** 2  # sum (y - m0)^2
    quad = (c2 - v0 * c1 ** 2 / (sigma2 + n * v0)) / sigma2
    logdet = n * np.log(sigma2) + np.log1p(n * v0 / sigma2)
    return -0.5 * (n * LOG_2PI + logdet + quad)
