"""From-scratch implementations against production libraries (ruptures, river, hmmlearn, statsmodels, scipy)."""
import numpy as np
import pytest

from ftm.detectors import (GaussianHSMM, NormalMeanCost, NormalMeanVarCost, binary_segmentation, cusum_ks_test,
                           ols_cusum_test, optimal_partitioning, page_hinkley, pelt, segment_neighbourhood)
from ftm.simulate import piecewise


def _signal(seed=0):
    x, cps = piecewise([(60, 0.0, 1.0), (40, 3.0, 1.0), (50, -1.0, 2.0), (50, 1.5, 0.7)], rng=seed)
    return x, cps


def test_pelt_equals_optimal_partitioning():
    x, _ = _signal(1)
    for cost in (NormalMeanCost(1.0).fit(x), NormalMeanVarCost().fit(x)):
        for beta in (3.0, 10.0, 30.0):
            a = pelt(cost, x.size, beta)
            b = optimal_partitioning(cost, x.size, beta)
            np.testing.assert_array_equal(a.changepoints, b.changepoints)
            assert a.cost == pytest.approx(b.cost)
            assert a.extra["evaluations"] < b.extra["evaluations"]


def test_pelt_matches_ruptures():
    rpt = pytest.importorskip("ruptures")
    x, _ = _signal(2)
    for beta in (5.0, 20.0):
        ours = pelt(NormalMeanCost(1.0).fit(x), x.size, beta, min_size=2)
        theirs = rpt.Pelt(model="l2", min_size=2, jump=1).fit(x).predict(pen=beta)[:-1]
        np.testing.assert_array_equal(ours.changepoints, theirs)
        ours = pelt(NormalMeanVarCost(add=1e-6).fit(x), x.size, beta, min_size=2)
        theirs = rpt.Pelt(model="normal", min_size=2, jump=1).fit(x).predict(pen=beta)[:-1]
        np.testing.assert_array_equal(ours.changepoints, theirs)


def test_segment_neighbourhood_matches_ruptures_dynp():
    rpt = pytest.importorskip("ruptures")
    x, _ = _signal(3)
    sn = segment_neighbourhood(NormalMeanCost(1.0).fit(x), x.size, k_max=4, min_size=2)
    for k in (1, 2, 3, 4):
        theirs = rpt.Dynp(model="l2", min_size=2, jump=1).fit(x).predict(n_bkps=k)[:-1]
        np.testing.assert_array_equal(sn["changepoints"][k], theirs)
    assert np.all(np.diff(sn["costs"]) <= 1e-9)


def test_binary_segmentation_matches_ruptures():
    rpt = pytest.importorskip("ruptures")
    x, _ = _signal(4)
    for k in (1, 2, 3):
        ours = binary_segmentation(NormalMeanCost(1.0).fit(x), x.size, n_cps=k, min_size=2)
        theirs = rpt.Binseg(model="l2", min_size=2, jump=1).fit(x).predict(n_bkps=k)[:-1]
        np.testing.assert_array_equal(ours.changepoints, theirs)


@pytest.mark.parametrize("params", [dict(delta=0.005, threshold=50.0, alpha=1 - 0.0001, min_instances=30, mode="both"),
                                    dict(delta=0.1, threshold=8.0, alpha=1.0, min_instances=10, mode="up"),
                                    dict(delta=0.05, threshold=5.0, alpha=0.999, min_instances=5, mode="down")])
def test_page_hinkley_matches_river(params):
    drift = pytest.importorskip("river.drift")
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.normal(0, 1, 400), rng.normal(1.5, 1, 300), rng.normal(-1, 1, 300)])
    ph = drift.PageHinkley(**params)
    theirs = []
    for i, v in enumerate(x):
        ph.update(float(v))
        if ph.drift_detected:
            theirs.append(i)
    ours = page_hinkley(x, **params)
    assert len(theirs) > 0
    np.testing.assert_array_equal(ours.alarms, theirs)


def test_hsmm_with_geometric_durations_is_an_hmm():
    hmm = pytest.importorskip("hmmlearn.hmm")
    rng = np.random.default_rng(8)
    T = 160
    P = np.array([[0.95, 0.03, 0.02], [0.04, 0.9, 0.06], [0.05, 0.05, 0.9]])
    pi = np.array([0.5, 0.3, 0.2])
    means = np.array([-1.0, 0.5, 2.0])
    variances = np.array([0.5, 1.0, 0.8])
    m = hmm.GaussianHMM(n_components=3, covariance_type="diag", init_params="", params="")
    m.startprob_, m.transmat_ = pi, P
    m.means_ = means[:, None]
    m.covars_ = variances[:, None]
    X, _ = m.sample(T, random_state=3)
    h = GaussianHSMM.from_hmm(pi, P, means, variances, D=T)
    post = h.forward_backward(X[:, 0])
    assert post.loglik == pytest.approx(m.score(X), abs=1e-8)
    assert post.loglik_backward == pytest.approx(post.loglik, abs=1e-8)
    np.testing.assert_allclose(post.gamma, m.predict_proba(X), atol=1e-8)
    states, _ = h.viterbi(X[:, 0])
    np.testing.assert_array_equal(states, m.predict(X))


def test_ols_cusum_matches_statsmodels():
    diag = pytest.importorskip("statsmodels.stats.diagnostic")
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(9)
    x = rng.normal(size=200)
    y = 1.0 + np.where(np.arange(200) < 120, 0.5, 1.2) * x + rng.normal(size=200)
    res = sm.OLS(y, sm.add_constant(x)).fit()
    for ddof in (0, 2):
        theirs = diag.breaks_cusumolsresid(res.resid, ddof=ddof)
        ours = ols_cusum_test(res.resid, ddof=ddof)
        assert ours["statistic"] == pytest.approx(theirs[0], rel=1e-12)
        assert ours["p_value"] == pytest.approx(theirs[1], rel=1e-10)


def test_cusum_ks_null_distribution_is_kolmogorov():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(10)
    n = 1000
    vals = np.array([cusum_ks_test(rng.normal(size=n), sigma=1.0)["statistic"] for _ in range(2000)])
    # The maximum over n grid points sits below the continuous supremum of the Brownian bridge; the usual
    # continuity correction shifts the boundary by 0.5826 / sqrt(n). The test is therefore slightly conservative.
    q95 = np.quantile(vals, 0.95)
    assert q95 == pytest.approx(stats.kstwobign.isf(0.05) - 0.5826 / np.sqrt(n), rel=0.03)
    size = np.mean(vals > stats.kstwobign.isf(0.05))
    assert 0.02 < size <= 0.06
