"""Bayesian detectors against brute-force enumeration of every segmentation."""
import numpy as np
import pytest

from ftm.detectors import (ConstantHazard, GaussianKnownVariance, NormalInverseGamma, PoissonGamma, ZeroMeanNormalIG,
                           bocpd, enumerate_posterior, fearnhead, segment_logml_matrix)
from ftm.detectors.bayes_offline import enumerate_last_start_posterior
from ftm.detectors.models import BayesianLinearRegression, ZeroMeanInverseWishart


def _series(n=10, seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0, 1, n // 2), rng.normal(2.5, 1.5, n - n // 2)])


@pytest.mark.parametrize("model", [NormalInverseGamma(0.0, 0.5, 2.0, 2.0), ZeroMeanNormalIG(2.0, 2.0),
                                   GaussianKnownVariance(0.0, 4.0, 1.5)])
def test_closed_form_segment_marginal_equals_chain_rule(model):
    y = _series(12, 1)
    L = segment_logml_matrix(y, model)
    for a, b in [(0, 12), (2, 7), (5, 6), (3, 11)]:
        assert L[a, b] == pytest.approx(model.log_marginal(y[a:b]), rel=1e-10, abs=1e-10)


@pytest.mark.parametrize("model", [NormalInverseGamma(0.0, 0.5, 2.0, 2.0), ZeroMeanNormalIG(2.0, 2.0)])
def test_fearnhead_matches_enumeration(model):
    y = _series(11, 2)
    res = fearnhead(y, model, p_change=0.15, max_segments=11)
    cp, ev = enumerate_posterior(y, model, p_change=0.15)
    np.testing.assert_allclose(res.cp_prob, cp, atol=1e-12)
    assert res.log_evidence == pytest.approx(ev, abs=1e-10)
    assert res.n_cp_pmf.sum() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("model", [NormalInverseGamma(0.0, 0.5, 2.0, 2.0), ZeroMeanNormalIG(2.0, 2.0),
                                   GaussianKnownVariance(0.0, 4.0, 1.5)])
def test_bocpd_run_length_posterior_matches_enumeration(model):
    y = _series(10, 3)
    p = 0.2
    res = bocpd(y, model, ConstantHazard(1.0 / p), prune_threshold=0.0, store_max=10)
    for t in range(1, y.size):
        exact = enumerate_last_start_posterior(y[: t + 1], model, p_change=p)   # P(last regime starts at s)
        run = res.rl_posterior[t, : t + 1]                                     # P(r_t = r)
        np.testing.assert_allclose(run, exact[t - np.arange(t + 1)], atol=1e-6)   # r_t = r <=> start s = t - r


def test_bocpd_evidence_equals_fearnhead_evidence():
    y = _series(30, 4)
    m = NormalInverseGamma(0.0, 0.5, 2.0, 2.0)
    res = bocpd(y, m, ConstantHazard(10.0), prune_threshold=0.0)
    fh = fearnhead(y, m, p_change=0.1)
    assert res.log_evidence == pytest.approx(fh.log_evidence, abs=1e-9)


def test_bocpd_cp_probability_is_informative():
    """With this indexing P(r_t = 0 | x_1:t) responds to the data (it is not the constant hazard)."""
    rng = np.random.default_rng(5)
    y = np.concatenate([rng.normal(0, 1, 80), rng.normal(6, 1, 40)])
    res = bocpd(y, NormalInverseGamma(0.0, 0.1, 2.0, 1.0), ConstantHazard(100.0))
    assert res.cp_prob[80] > 0.5
    assert np.median(res.cp_prob[10:80]) < 0.05


def test_pruning_changes_little():
    rng = np.random.default_rng(6)
    y = np.concatenate([rng.normal(0, 1, 150), rng.normal(2, 1, 150)])
    m = NormalInverseGamma(0.0, 0.1, 2.0, 1.0)
    full = bocpd(y, m, ConstantHazard(100.0), prune_threshold=0.0, store_max=300)
    pruned = bocpd(y, m, ConstantHazard(100.0), prune_threshold=1e-10, store_max=300)
    assert np.max(np.abs(full.rl_posterior - pruned.rl_posterior)) < 1e-6
    assert pruned.n_runs.max() < full.n_runs.max()


def test_regression_and_wishart_models_are_proper_predictives():
    """Predictive densities integrate to one (checked by quadrature / Monte Carlo identities)."""
    reg = BayesianLinearRegression(m0=[0.0, 1.0], V0=2.0, alpha0=3.0, beta0=2.0)
    st = reg.prior()
    z = np.array([1.0, 0.7])
    grid = np.linspace(-40, 40, 40001)
    dens = np.exp([reg.logpred(st, np.r_[y, z])[0] for y in grid])
    assert np.trapezoid(dens, grid) == pytest.approx(1.0, abs=1e-4)
    # sequential updates == batch posterior mean of beta
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(50), rng.normal(size=50)])
    y = X @ np.array([0.5, -1.2]) + 0.3 * rng.normal(size=50)
    for i in range(50):
        st = reg.update(st, np.r_[y[i], X[i]])
    V0inv = np.linalg.inv(reg.V0)
    Vn = np.linalg.inv(V0inv + X.T @ X)
    mn = Vn @ (V0inv @ reg.m0 + X.T @ y)
    np.testing.assert_allclose(st["m"][0], mn, atol=1e-10)
    np.testing.assert_allclose(st["V"][0], Vn, atol=1e-10)
    iw = ZeroMeanInverseWishart(nu0=6.0, Psi0=np.array([[2.0, 0.5], [0.5, 1.0]]))
    s = iw.prior()
    g = np.linspace(-15, 15, 601)
    G1, G2 = np.meshgrid(g, g)
    vals = np.exp(np.array([iw.logpred(s, np.array([a, b]))[0] for a, b in zip(G1.ravel(), G2.ravel())]))
    assert vals.sum() * (g[1] - g[0]) ** 2 == pytest.approx(1.0, abs=2e-3)


def test_poisson_gamma_marginal():
    m = PoissonGamma(2.0, 1.0)
    st = m.prior()
    ks = np.arange(0, 200)
    assert np.exp([m.logpred(st, k)[0] for k in ks]).sum() == pytest.approx(1.0, abs=1e-10)
