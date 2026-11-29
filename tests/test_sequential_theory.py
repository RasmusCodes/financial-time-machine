"""CUSUM, SPRT and likelihood-ratio tests against their theory (exact Markov-chain results and Monte Carlo)."""
import numpy as np
import pytest

from ftm.detectors import (andrews_critical_values, arl_brook_evans, arl_cusum, arl_monte_carlo, arl_siegmund, cusum,
                           gaussian_llr, h_for_arl0, llr_cusum, self_starting_transform, shiryaev, sprt, sprt_markov,
                           wald_oc_asn_gaussian)
from ftm.detectors.cusum import self_starting_cusum
from ftm.detectors.lrt import chow_test, glr_mean_online, mean_change_profile, single_change_test


def test_tabular_cusum_equals_llr_cusum_scaled():
    rng = np.random.default_rng(0)
    z = rng.normal(size=500) + np.r_[np.zeros(300), np.ones(200)]
    delta = 1.0
    a = cusum(z, k=delta / 2, h=4.0, two_sided=False)
    b = llr_cusum(delta * (z - delta / 2), h=4.0 * delta)
    np.testing.assert_array_equal(a.alarms, b.alarms)
    np.testing.assert_allclose(a.extra["upper"], b.statistic / delta)


def test_brook_evans_converges_and_matches_published_values():
    # Two-sided tabular CUSUM, k = 0.5: ARL0 ~ 465 at h = 5 and ~ 168 at h = 4 (Montgomery, Table 9.3 lineage)
    assert arl_cusum(0.5, 5.0) == pytest.approx(465, rel=0.01)
    assert arl_cusum(0.5, 4.0) == pytest.approx(168, rel=0.01)
    one = [arl_brook_evans(0.5, 4.0, m=m) for m in (100, 300, 600)]
    assert abs(one[2] - one[1]) < abs(one[1] - one[0]) + 1e-9
    # Siegmund's approximation is within a few percent in the one-sided case
    assert arl_siegmund(0.5, 4.0) == pytest.approx(one[2], rel=0.05)
    # out-of-control ARL for a one-sigma shift, h = 5: about 10.4
    assert arl_cusum(0.5, 5.0, mu=1.0) == pytest.approx(10.4, rel=0.03)


@pytest.mark.slow
def test_brook_evans_matches_monte_carlo():
    exact = arl_cusum(0.5, 4.0)
    mc, se = arl_monte_carlo(0.5, 4.0, n_runs=3000, rng=1)
    assert abs(mc - exact) < 4 * se


def test_h_for_arl0_inverts():
    h = h_for_arl0(0.5, 500.0)
    assert arl_cusum(0.5, h) == pytest.approx(500.0, rel=1e-4)


def test_self_starting_transform_is_standard_normal():
    rng = np.random.default_rng(2)
    u = np.concatenate([self_starting_transform(rng.normal(5, 3, 60)) for _ in range(300)])
    u = u[np.isfinite(u)]
    assert abs(u.mean()) < 0.03 and abs(u.std() - 1) < 0.03
    from scipy import stats
    assert stats.kstest(u, "norm").pvalue > 0.001


def test_self_starting_cusum_detects_shift_and_rebaselines():
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(10, 2, 80), rng.normal(14, 2, 80), rng.normal(8, 2, 80)])
    r = self_starting_cusum(x, k=0.5, h=5.0)
    assert any(80 <= a < 100 for a in r.alarms)
    assert any(160 <= a < 185 for a in r.alarms)


def test_sprt_wald_vs_exact_markov():
    for theta in (0.0, 0.25, 0.5, 1.0):
        oc_w, asn_w = wald_oc_asn_gaussian(theta, 0.0, 0.5, 1.0, 0.05, 0.05)
        oc_m, asn_m = sprt_markov(theta, 0.0, 0.5, 1.0, 0.05, 0.05)
        # Wald ignores the overshoot: OC within a few points, ASN biased down by a few observations
        assert abs(oc_w[0] - oc_m) < 0.03
        assert asn_m >= asn_w[0] - 1.0
    # realised error rates are at most nominal (Wald's inequalities)
    assert 1 - sprt_markov(0.0, 0.0, 0.5, 1.0, 0.05, 0.05)[0] <= 0.05 + 1e-3
    assert sprt_markov(0.5, 0.0, 0.5, 1.0, 0.05, 0.05)[0] <= 0.05 + 1e-3


@pytest.mark.slow
def test_sprt_markov_matches_simulation():
    rng = np.random.default_rng(4)
    dec, ns = [], []
    for _ in range(4000):
        r = sprt(gaussian_llr(rng.normal(0.2, 1.0, 2000), 0.0, 0.5, 1.0), 0.05, 0.05)
        dec.append(r.decision == "H0")
        ns.append(r.n)
    oc, asn = sprt_markov(0.2, 0.0, 0.5, 1.0, 0.05, 0.05)
    assert np.mean(dec) == pytest.approx(oc, abs=0.025)
    assert np.mean(ns) == pytest.approx(asn, rel=0.04)


def test_shiryaev_posterior_rises_after_change():
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.normal(0, 1, 200), rng.normal(1, 1, 100)])
    r = shiryaev(gaussian_llr(x, 0.0, 1.0, 1.0), rho=0.005, threshold=0.99)
    assert r.statistic[150] < 0.5
    assert r.alarms.size and r.alarms[0] >= 195


def test_mean_change_profile_known_sigma_formula():
    rng = np.random.default_rng(6)
    x = rng.normal(size=30)
    prof = mean_change_profile(x, sigma=1.0)
    tau = 12
    m1, m2 = x[:tau].mean(), x[tau:].mean()
    assert prof[tau - 1] == pytest.approx(tau * (30 - tau) / 30 * (m1 - m2) ** 2)


def test_single_change_test_size_and_power():
    rng = np.random.default_rng(7)
    p_null = [single_change_test(rng.normal(size=40), "mean", n_mc=300, rng=i)["p_value"] for i in range(60)]
    assert np.mean(np.asarray(p_null) < 0.05) < 0.15
    x = np.r_[rng.normal(0, 1, 20), rng.normal(1.5, 1, 20)]
    r = single_change_test(x, "mean", n_mc=500, rng=1)
    assert r["p_value"] < 0.01 and abs(r["tau"] - 20) <= 3


def test_andrews_critical_values():
    cv = andrews_critical_values(q=1, trim=0.15, n_sim=4000, n_grid=1000, rng=1)
    # Andrews (1993), Table 1, p = 1, pi0 = 0.15: 7.12 (10%), 8.68 (5%), 12.16 (1%)
    assert cv[0.10] == pytest.approx(7.12, rel=0.06)
    assert cv[0.05] == pytest.approx(8.68, rel=0.06)


def test_chow_matches_dummy_regression_f():
    rng = np.random.default_rng(8)
    n = 120
    x = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x])
    y = X @ [1.0, 0.5] + np.where(np.arange(n) >= 70, 0.8, 0.0) * x + rng.normal(size=n)
    r = chow_test(y, X, 70)
    D = (np.arange(n) >= 70).astype(float)
    Xu = np.column_stack([X, D[:, None] * X])
    rss_u = np.sum((y - Xu @ np.linalg.lstsq(Xu, y, rcond=None)[0]) ** 2)
    rss_r = np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2)
    F = ((rss_r - rss_u) / 2) / (rss_u / (n - 4))
    assert r["F"] == pytest.approx(F)


def test_glr_detects_unknown_shift_sizes():
    rng = np.random.default_rng(9)
    for d in (0.7, 2.5):
        z = np.r_[rng.normal(size=300), rng.normal(d, 1, 100)]
        r = glr_mean_online(z, window=200, threshold=8.0)
        assert any(300 <= a < 360 for a in r.alarms)
