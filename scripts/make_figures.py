"""Figures for the tutorial (docs/figures/tutorial_*.png) - synthetic data, seeded, every intermediate quantity shown.

    python scripts/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ftm.detectors import (ConstantHazard, GaussianHSMM, NormalInverseGamma, NormalMeanCost, arl_brook_evans,  # noqa: E402
                           arl_monte_carlo, arl_siegmund, bocpd, cusum, fearnhead, gaussian_llr, mean_change_profile,
                           optimal_partitioning, pelt, segment_neighbourhood, self_starting_transform, sprt,
                           sprt_markov, wald_oc_asn_gaussian, andrews_critical_values)
from ftm.detectors.bayes_offline import enumerate_last_start_posterior, segment_logml_matrix, _length_priors  # noqa: E402

FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.titlesize": 10, "text.parse_math": False})
C = {"data": "#2f2e2a", "a": "#14594b", "b": "#b45a14", "c": "#2b5c9e", "grey": "#9a978e", "red": "#b42318"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_cusum():
    rng = np.random.default_rng(1)
    z = np.r_[rng.normal(0, 1, 100), rng.normal(1, 1, 60)]
    k, h = 0.5, 5.0
    r = cusum(z, k=k, h=h, two_sided=False, restart=False)
    walk = np.cumsum(z - k)
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 6.4), sharex=True)
    ax[0].plot(z, ".", ms=3, color=C["data"])
    ax[0].axvline(100, color=C["grey"], ls="--", lw=1)
    ax[0].set_title("Standardised data z_t (true change at t = 100: mean 0 -> 1)")
    ax[1].plot(walk, color=C["c"], lw=1.2, label="random walk W_t = sum (z_i - k)")
    ax[1].plot(np.minimum.accumulate(walk), color=C["grey"], lw=1, ls=":", label="running minimum of W")
    ax[1].legend(frameon=False, loc="upper left")
    ax[1].set_title("CUSUM = how far the walk has climbed above its running minimum")
    ax[2].plot(r.extra["upper"], color=C["a"], lw=1.4, label="S_t = max(0, S_{t-1} + z_t - k) = W_t - min W")
    ax[2].axhline(h, color=C["red"], lw=1, label=f"threshold h = {h}")
    al = cusum(z, k=k, h=h, two_sided=False).alarms
    if al.size:
        ax[2].axvline(al[0], color=C["red"], ls="--", lw=1)
        loc = cusum(z, k=k, h=h, two_sided=False).locations[0]
        ax[2].axvline(loc, color=C["b"], ls="--", lw=1)
        ax[2].text(loc - 2, h * 2.2, f"estimated change = last zero + 1 = {loc}", color=C["b"], ha="right")
        ax[2].text(al[0] + 2, h * 1.25, f"alarm at {al[0]}", color=C["red"])
    ax[2].legend(frameon=False, loc="upper left")
    ax[2].set_xlabel("t")
    save(fig, "tutorial_cusum_walk.png")


def fig_arl():
    hs = np.linspace(1.5, 6, 10)
    be = [arl_brook_evans(0.5, h, 0.0) for h in hs]
    sg = [arl_siegmund(0.5, h, 0.0) for h in hs]
    mc = [arl_monte_carlo(0.5, h, 0.0, n_runs=400, two_sided=False, rng=i) for i, h in enumerate(hs)]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    ax[0].plot(hs, be, color=C["a"], lw=1.6, label="Brook-Evans Markov chain (m = 300)")
    ax[0].plot(hs, sg, color=C["b"], lw=1.2, ls="--", label="Siegmund approximation")
    ax[0].errorbar(hs, [m for m, _ in mc], yerr=[2 * s for _, s in mc], fmt="o", ms=3, color=C["data"], label="Monte Carlo +- 2 se")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("threshold h")
    ax[0].set_ylabel("in-control ARL (one-sided, k = 0.5)")
    ax[0].legend(frameon=False, fontsize=8)
    ms = [20, 50, 100, 200, 400, 800]
    vals = [arl_brook_evans(0.5, 4.0, 0.0, m=m) for m in ms]
    ax[1].plot(ms, vals, "o-", color=C["a"])
    ax[1].set_xscale("log")
    ax[1].set_xlabel("number of states m")
    ax[1].set_ylabel("ARL at h = 4")
    ax[1].set_title("discretisation converges")
    save(fig, "tutorial_arl_methods.png")


def fig_sprt():
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
    for i in range(12):
        th = 0.0 if i < 6 else 0.5
        r = sprt(gaussian_llr(rng.normal(th, 1, 300), 0.0, 0.5, 1.0), 0.05, 0.05)
        ax[0].plot(np.r_[0, r.path], color=C["a"] if th == 0 else C["b"], lw=0.8, alpha=0.8)
    a, b = r.a, r.b
    ax[0].axhline(a, color=C["red"], lw=1)
    ax[0].axhline(b, color=C["red"], lw=1)
    ax[0].set_title("log-likelihood-ratio paths (green: H0 true, orange: H1 true)")
    ax[0].set_xlabel("n")
    th = np.linspace(-0.25, 0.75, 21)
    oc_w, asn_w = wald_oc_asn_gaussian(th, 0.0, 0.5, 1.0, 0.05, 0.05)
    ex = np.array([sprt_markov(t, 0.0, 0.5, 1.0, 0.05, 0.05) for t in th])
    ax[1].plot(th, oc_w, color=C["b"], ls="--", label="Wald (no overshoot)")
    ax[1].plot(th, ex[:, 0], color=C["a"], label="exact (Markov chain)")
    ax[1].set_title("OC(theta) = P(accept H0)")
    ax[1].legend(frameon=False)
    ax[2].plot(th, asn_w, color=C["b"], ls="--", label="Wald")
    ax[2].plot(th, ex[:, 1], color=C["a"], label="exact")
    ax[2].set_title("expected sample size")
    ax[2].set_xlabel("true mean theta")
    ax[2].legend(frameon=False)
    save(fig, "tutorial_sprt.png")


def fig_bocpd():
    rng = np.random.default_rng(4)
    x = np.r_[rng.normal(0, 1, 70), rng.normal(3, 1, 50), rng.normal(1, 0.5, 60)]
    m = NormalInverseGamma(0.0, 0.1, 2.0, 1.0)
    r = bocpd(x, m, ConstantHazard(50), window=5, threshold=0.5, store_max=180)
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1.6, 1]})
    ax[0].plot(x, ".", ms=3, color=C["data"])
    ax[0].plot(r.params["mean"], color=C["a"], lw=1.2, label="run-length-averaged regime mean")
    for c in (70, 120):
        ax[0].axvline(c, color=C["grey"], ls="--", lw=1)
    ax[0].legend(frameon=False)
    R = r.rl_posterior[:, :180].T
    ax[1].imshow(np.log10(np.maximum(R, 1e-6)), aspect="auto", origin="lower", cmap="Greens", vmin=-6, vmax=0)
    ax[1].plot(r.map_rl, color=C["red"], lw=0.8, label="MAP run length")
    ax[1].set_ylabel("run length r")
    ax[1].set_title("log10 P(r_t = r | x_1..x_t): the filter's belief about how long the current regime has lasted")
    ax[1].legend(frameon=False, loc="upper left")
    ax[2].plot(r.recent_prob, color=C["a"], label="P(r_t < 5): a change in the last 5 steps")
    ax[2].plot(r.cp_prob, color=C["b"], lw=0.8, label="P(r_t = 0)")
    ax[2].axhline(0.5, color=C["red"], lw=1)
    for a in r.alarms:
        ax[2].axvline(a, color=C["red"], ls=":", lw=1)
    ax[2].legend(frameon=False, loc="upper right")
    ax[2].set_xlabel("t")
    save(fig, "tutorial_bocpd_run_length.png")
    # exactness: one time step against brute-force enumeration
    y = x[60:72]
    mm = NormalInverseGamma(0.0, 0.1, 2.0, 1.0)
    rr = bocpd(y, mm, ConstantHazard(1 / 0.15), prune_threshold=0.0, store_max=12)
    ex = enumerate_last_start_posterior(y, mm, p_change=0.15)
    t = y.size - 1
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.bar(np.arange(t + 1) - 0.2, rr.rl_posterior[t, : t + 1], width=0.4, color=C["a"], label="BOCPD recursion")
    ax.bar(np.arange(t + 1) + 0.2, ex[t - np.arange(t + 1)], width=0.4, color=C["b"], label="enumerate all 2^11 segmentations")
    ax.set_xlabel("run length r at the last step")
    ax.set_ylabel("posterior probability")
    ax.legend(frameon=False)
    save(fig, "tutorial_bocpd_vs_enumeration.png")


def fig_lr():
    rng = np.random.default_rng(5)
    x = np.r_[rng.normal(0, 1, 60), rng.normal(1.0, 1, 40)]
    prof = mean_change_profile(x, sigma=1.0)
    null = np.array([np.max(mean_change_profile(rng.normal(size=100), sigma=1.0)[14:85]) for _ in range(3000)])
    cv = andrews_critical_values(q=1, trim=0.15, n_sim=3000, n_grid=1000, rng=1)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(np.arange(1, 100), prof, color=C["a"])
    ax[0].axvline(60, color=C["grey"], ls="--", lw=1)
    ax[0].axvline(int(np.argmax(prof)) + 1, color=C["red"], lw=1)
    ax[0].set_title("2 log Lambda(tau): one change after tau observations")
    ax[0].set_xlabel("tau")
    ax[1].hist(null, bins=60, density=True, color=C["grey"], alpha=0.7, label="max over 15-85% under H0 (simulated)")
    ax[1].axvline(stats.chi2.ppf(0.95, 1), color=C["b"], ls="--", label="chi2(1) 95% - wrong, tau was searched")
    ax[1].axvline(cv[0.05], color=C["a"], label=f"Andrews sup-F 95% = {cv[0.05]:.2f}")
    ax[1].axvline(np.max(prof[14:85]), color=C["red"], label="observed")
    ax[1].legend(frameon=False, fontsize=7)
    save(fig, "tutorial_lr_profile.png")


def fig_pelt():
    rng = np.random.default_rng(6)
    segs = []
    for _ in range(12):
        L = int(rng.integers(40, 120))
        segs.append(rng.normal(rng.normal(0, 2), 1, L))
    x = np.concatenate(segs)
    n = x.size
    c = NormalMeanCost(1.0).fit(x)
    beta = 2 * np.log(n)
    p = pelt(c, n, beta)
    o = optimal_partitioning(c, n, beta)
    sn = segment_neighbourhood(c, n, 20)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    ax[0].plot(x, ".", ms=2, color=C["data"])
    edges = [0] + p.changepoints.tolist() + [n]
    for a, b in zip(edges[:-1], edges[1:]):
        ax[0].hlines(x[a:b].mean(), a, b, color=C["a"], lw=2)
    ax[0].set_title(f"PELT segmentation ({p.changepoints.size} changes; identical to OP: "
                    f"{np.array_equal(p.changepoints, o.changepoints)})")
    t = np.arange(n + 1)
    ax[1].plot(t, p.extra["candidates"], color=C["a"], lw=1, label="PELT candidates")
    ax[1].plot(t, np.maximum(t, 0), color=C["grey"], lw=1, ls="--", label="optimal partitioning (all s < t)")
    ax[1].set_title(f"cost evaluations: PELT {p.extra['evaluations']:,} vs OP {o.extra['evaluations']:,}")
    ax[1].legend(frameon=False)
    ax[2].plot(range(21), sn["costs"], "o-", ms=3, color=C["a"], label="best cost with k changes")
    ax[2].plot(range(21), sn["costs"] + beta * np.arange(21), color=C["b"], label="+ BIC penalty")
    ax[2].axvline(p.changepoints.size, color=C["red"], ls="--", lw=1)
    ax[2].set_xlabel("number of changes k")
    ax[2].legend(frameon=False)
    save(fig, "tutorial_pelt.png")


def fig_fearnhead():
    rng = np.random.default_rng(7)
    x = np.r_[rng.normal(0, 1, 50), rng.normal(2, 1, 30), rng.normal(0.5, 1, 40)]
    m = NormalInverseGamma(float(np.median(x)), 0.05, 2.0, 1.0)
    f = fearnhead(x, m, p_change=1 / 40, max_segments=8)
    L = segment_logml_matrix(x, m)
    lg, ls = _length_priors(x.size, 1 / 40)
    samples = f.sample(L, lg, ls, n_samples=30, rng=1)
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 6), sharex=True)
    ax[0].plot(x, ".", ms=3, color=C["data"])
    for s in samples:
        for c in s:
            ax[0].axvline(c, color=C["a"], alpha=0.12, lw=1)
    ax[0].set_title("30 segmentations drawn from the exact posterior")
    p = f.cp_prob.copy()
    p[0] = np.nan
    ax[1].bar(np.arange(x.size), p, color=C["a"])
    ax[1].set_title("P(a regime starts at t | all data)  (forward F(t) x backward Q(t) / Q(0))")
    ax[2].bar(range(len(f.n_cp_pmf)), f.n_cp_pmf, color=C["b"])
    ax[2].set_title("posterior of the number of change points")
    save(fig, "tutorial_fearnhead.png")


def fig_hsmm():
    D = 200
    pmf = GaussianHSMM.negbin_pmf(60, 20, D)
    d = np.arange(1, D + 1)
    geo = (1 / 60) * (1 - 1 / 60) ** (d - 1)
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.plot(d, pmf, color=C["a"], label="semi-Markov: negative binomial, mean 60")
    ax.plot(d, geo, color=C["b"], ls="--", label="Markov: geometric, mean 60")
    ax.set_xlabel("regime length d")
    ax.set_ylabel("P(d)")
    ax.legend(frameon=False)
    save(fig, "tutorial_hsmm_durations.png")


def fig_selfstart():
    rng = np.random.default_rng(8)
    u = np.concatenate([self_starting_transform(rng.normal(50, 7, 40), min_obs=3) for _ in range(200)])
    u = np.sort(u[np.isfinite(u)])
    q = stats.norm.ppf((np.arange(1, u.size + 1) - 0.5) / u.size)
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot(q, u, ".", ms=2, color=C["a"])
    ax.plot([-4, 4], [-4, 4], color=C["grey"], lw=1)
    ax.set_xlabel("N(0,1) quantile")
    ax.set_ylabel("Hawkins score u")
    ax.set_title("self-starting scores are exactly N(0,1)")
    save(fig, "tutorial_self_starting_qq.png")


if __name__ == "__main__":
    for f in (fig_cusum, fig_arl, fig_sprt, fig_bocpd, fig_lr, fig_pelt, fig_fearnhead, fig_hsmm, fig_selfstart):
        f()
