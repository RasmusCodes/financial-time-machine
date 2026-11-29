"""CUSUM (Page 1954) and its average run length.

Log-likelihood-ratio form
-------------------------
For i.i.d. data with density f0 before a change and f1 after it, let s_t = log f1(x_t) / f0(x_t). The CUSUM
statistic

    S_t = max(0, S_{t-1} + s_t),   S_0 = 0,   alarm when S_t >= h,

equals max_{k <= t} sum_{i=k}^t s_i: the log-likelihood ratio of "a change happened at the most favourable k"
against "no change". It is a sequence of SPRTs whose lower boundary sits at 0, and it is optimal in Lorden's
minimax sense (Moustakides 1986): no detector with the same false-alarm rate has a smaller worst-case delay.

Tabular (standardised) form
---------------------------
For a Gaussian mean shift mu0 -> mu1 with known sigma, z_t = (x_t - mu0) / sigma and delta = (mu1 - mu0)/sigma,
s_t = delta (z_t - delta / 2). Dividing by delta gives the form used in quality control:

    C+_t = max(0, C+_{t-1} + z_t - k),   C-_t = max(0, C-_{t-1} - z_t - k),   k = delta / 2,

with threshold h in standard-deviation units.

Self-starting CUSUM (Hawkins 1987)
----------------------------------
When mu0 and sigma are unknown, each new point is standardised with the mean and standard deviation of the points
seen so far in the current regime; under no change
    T_n = (x_n - xbar_{n-1}) / (s_{n-1} sqrt(1 + 1/(n-1)))  ~  Student-t with n - 2 d.o.f.,
and u_n = Phi^{-1}(F_{t, n-2}(T_n)) is exactly N(0, 1) and i.i.d. Only past data are used, so the transform is
point-in-time safe.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import brentq

from .base import OnlineResult


def cusum(z, k: float = 0.5, h: float = 5.0, two_sided: bool = True, restart: bool = True,
          start: int = 0) -> OnlineResult:
    """Tabular CUSUM on standardised data z. Alarms when either arm reaches h; arms restart at 0 after an alarm.

    The estimated change time for an alarm is the observation after the arm last stood at zero - the maximum
    likelihood estimate of the change time when the pre- and post-change means are known.
    """
    z = np.asarray(z, dtype=float)
    T = z.size
    up = np.zeros(T)
    lo = np.zeros(T)
    cu = cl = 0.0
    last_zero_u = last_zero_l = start - 1
    alarms, locs = [], []
    for t in range(T):
        if t < start or not np.isfinite(z[t]):
            up[t], lo[t] = cu, cl
            continue
        cu = max(0.0, cu + z[t] - k)
        cl = max(0.0, cl - z[t] - k) if two_sided else 0.0
        if cu == 0.0:
            last_zero_u = t
        if cl == 0.0:
            last_zero_l = t
        up[t], lo[t] = cu, cl
        if cu >= h or cl >= h:
            alarms.append(t)
            locs.append((last_zero_u if cu >= h else last_zero_l) + 1)
            if restart:
                cu = cl = 0.0
                last_zero_u = last_zero_l = t
    stat = np.maximum(up, lo)
    return OnlineResult(name="cusum", statistic=stat, threshold=float(h), alarms=np.asarray(alarms, dtype=int),
                        locations=np.asarray(locs, dtype=int), extra={"upper": up, "lower": lo, "k": k})


def llr_cusum(llr, h: float, restart: bool = True) -> OnlineResult:
    """CUSUM on arbitrary log-likelihood-ratio increments s_t (one-sided)."""
    s = np.asarray(llr, dtype=float)
    S = np.zeros(s.size)
    c, last_zero = 0.0, -1
    alarms, locs = [], []
    for t in range(s.size):
        c = max(0.0, c + s[t])
        if c == 0.0:
            last_zero = t
        S[t] = c
        if c >= h:
            alarms.append(t)
            locs.append(last_zero + 1)
            if restart:
                c, last_zero = 0.0, t
    return OnlineResult(name="llr_cusum", statistic=S, threshold=float(h), alarms=np.asarray(alarms, dtype=int),
                        locations=np.asarray(locs, dtype=int))


def self_starting_transform(x, min_obs: int = 3):
    """Hawkins' transform of a sequence into i.i.d. N(0,1) scores under 'no change' (NaN for the first points).

    u_n uses only x_1..x_{n-1}. ``min_obs`` previous points are required (>= 2 for a defined t distribution).
    """
    x = np.asarray(x, dtype=float)
    u = np.full(x.size, np.nan)
    ok = np.isfinite(x)
    xs = x[ok]
    if xs.size <= max(min_obs, 2):
        return u
    c = xs - xs[0]                                   # centre for numerical stability of the running moments
    n_prev = np.arange(xs.size)                      # observations before each point
    s1 = np.concatenate([[0.0], np.cumsum(c)[:-1]])
    s2 = np.concatenate([[0.0], np.cumsum(c * c)[:-1]])
    valid = n_prev >= max(min_obs, 2)
    npv = np.where(valid, n_prev, 2)
    mean = s1 / npv
    var = np.maximum((s2 - npv * mean * mean) / (npv - 1), 0.0)
    sd = np.sqrt(var)
    valid &= sd > 0
    Tn = np.where(valid, (c - mean) / np.where(sd > 0, sd, 1.0) / np.sqrt(1.0 + 1.0 / npv), 0.0)
    p = stats.t.cdf(Tn, df=npv - 1)
    z = stats.norm.ppf(np.clip(p, 1e-300, 1 - 1e-16))
    out = np.where(valid, z, np.nan)
    u[np.nonzero(ok)[0]] = out
    return u


def self_starting_cusum(x, k: float = 0.5, h: float = 5.0, min_obs: int = 4, two_sided: bool = True) -> OnlineResult:
    """Self-starting CUSUM that re-baselines at the estimated change point after every alarm.

    After an alarm at t with estimated change time c, the next regime's mean and variance are learnt from
    x_c, x_{c+1}, ... (the observations already judged to belong to the new regime), so no future data are used.
    """
    x = np.asarray(x, dtype=float)
    T = x.size
    stat = np.full(T, np.nan)
    up_all = np.full(T, np.nan)
    lo_all = np.full(T, np.nan)
    zs = np.full(T, np.nan)
    alarms, locs = [], []
    seg_start = 0
    t = 0
    while t < T:
        u = self_starting_transform(x[seg_start:], min_obs=min_obs)
        cu = cl = 0.0
        lz_u = lz_l = seg_start - 1
        fired = False
        for j in range(t - seg_start, u.size):
            tt = seg_start + j
            if not np.isfinite(u[j]):
                stat[tt] = np.nan
                continue
            zs[tt] = u[j]
            cu = max(0.0, cu + u[j] - k)
            cl = max(0.0, cl - u[j] - k) if two_sided else 0.0
            if cu == 0.0:
                lz_u = tt
            if cl == 0.0:
                lz_l = tt
            up_all[tt], lo_all[tt] = cu, cl
            stat[tt] = max(cu, cl)
            if cu >= h or cl >= h:
                c = (lz_u if cu >= h else lz_l) + 1
                alarms.append(tt)
                locs.append(c)
                seg_start = max(c, seg_start + 1)
                t = tt + 1
                fired = True
                break
        if not fired:
            break
    return OnlineResult(name="self_starting_cusum", statistic=stat, threshold=float(h),
                        alarms=np.asarray(alarms, dtype=int), locations=np.asarray(locs, dtype=int),
                        extra={"upper": up_all, "lower": lo_all, "z": zs, "k": k})


# ---------------------------------------------------------------------------------------------------------------
# Average run length (ARL)
# ---------------------------------------------------------------------------------------------------------------

def arl_siegmund(k: float, h: float, mu: float = 0.0) -> float:
    """Siegmund's (1985) approximation of the one-sided ARL when z ~ N(mu, 1).

    ARL ~ (exp(-2 D b) + 2 D b - 1) / (2 D^2),   D = mu - k,   b = h + 1.166   (ARL ~ b^2 when D = 0).
    The constant 1.166 = 2 * 0.583 corrects for the overshoot of the random walk over the boundary.
    """
    D = mu - k
    b = h + 1.166
    if abs(D) < 1e-10:
        return b * b
    return (np.exp(-2.0 * D * b) + 2.0 * D * b - 1.0) / (2.0 * D * D)


def arl_brook_evans(k: float, h: float, mu: float = 0.0, m: int = 300) -> float:
    """One-sided ARL by the Markov-chain method of Brook & Evans (1972).

    Discretise [0, h) into m states of width w = 2h / (2m - 1): state j represents the value c_j = j w and
    covers [(j - 1/2) w, (j + 1/2) w); state 0 also collects everything below w/2, because the statistic is
    reset to zero when it would go negative. The last state ends exactly at h. From state i the next value is
    c_i + z - k with z ~ N(mu, 1), so the transition probabilities are normal-CDF differences. With Q the
    (m x m) matrix of moves that stay below h, the expected times to absorption solve (I - Q) N = 1 and the ARL
    is N_0. As m grows this converges to the exact ARL (the solution of Page's integral equation).
    """
    w = 2.0 * h / (2 * m - 1)
    centres = np.arange(m) * w
    edges_hi = (np.arange(m) + 0.5) * w
    edges_lo = np.concatenate([[-np.inf], edges_hi[:-1]])
    drift = centres[:, None] - k + mu          # next value = drift + e, e ~ N(0, 1)
    Q = stats.norm.cdf(edges_hi[None, :] - drift) - stats.norm.cdf(edges_lo[None, :] - drift)
    N = np.linalg.solve(np.eye(m) - Q, np.ones(m))
    return float(N[0])


def arl_two_sided(arl_up: float, arl_down: float) -> float:
    """Combine one-sided ARLs: 1/ARL = 1/ARL+ + 1/ARL- (exact for k > 0 in the symmetric Gaussian case to a
    very good approximation; the two arms rarely interact)."""
    return 1.0 / (1.0 / arl_up + 1.0 / arl_down)


def arl_cusum(k: float, h: float, mu: float = 0.0, two_sided: bool = True, method: str = "brook_evans") -> float:
    f = arl_brook_evans if method == "brook_evans" else arl_siegmund
    up = f(k, h, mu)
    if not two_sided:
        return up
    down = f(k, h, -mu)
    return arl_two_sided(up, down)


def arl_monte_carlo(k: float, h: float, mu: float = 0.0, n_runs: int = 2000, max_len: int = 100_000,
                    two_sided: bool = True, rng=None) -> tuple[float, float]:
    """Simulated ARL and its standard error (runs censored at max_len are counted at max_len)."""
    rng = np.random.default_rng(rng)
    lengths = np.empty(n_runs)
    batch = 4096
    for i in range(n_runs):
        cu = cl = 0.0
        t = 0
        done = False
        while not done and t < max_len:
            z = rng.standard_normal(batch) + mu
            for v in z:
                t += 1
                cu = max(0.0, cu + v - k)
                if two_sided:
                    cl = max(0.0, cl - v - k)
                if cu >= h or cl >= h:
                    done = True
                    break
        lengths[i] = t
    return float(lengths.mean()), float(lengths.std(ddof=1) / np.sqrt(n_runs))


def h_for_arl0(k: float, arl0: float, two_sided: bool = True, method: str = "brook_evans") -> float:
    """Threshold h that gives the requested in-control ARL (bracket grown until the ARL exceeds the target)."""
    hi = 2.0
    while arl_cusum(k, hi, 0.0, two_sided, method) < arl0:
        hi *= 1.5
        if hi > 60:
            raise ValueError("target ARL too large for this k")
    return float(brentq(lambda h: arl_cusum(k, h, 0.0, two_sided, method) - arl0, 0.01, hi, xtol=1e-7))
