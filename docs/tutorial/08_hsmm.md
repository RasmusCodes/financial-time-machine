# 8. Hidden semi-Markov models

## Why not a plain HMM?

An HMM switches between $K$ hidden states with a transition matrix $P$. The time spent in state $k$ is geometric,
$P(d) = (1 - P_{kk})P_{kk}^{d-1}$: the most likely duration is always one step, and the chance of leaving does not depend
on how long the state has lasted. A credit cycle or a volatility regime does not behave like that. A hidden
*semi*-Markov model draws an explicit duration $d \sim p_k(d)$ on entering state $k$, emits $d$ observations, and then
jumps to $j \ne k$ with probability $A_{kj}$.

![Geometric versus negative-binomial durations](../figures/tutorial_hsmm_durations.png)

## Forward-backward for an explicit-duration model

Let $b_k(x)$ be the emission density (Gaussian here) and $E_k(s, e) = \sum_{u=s}^{e}\log b_k(x_u)$, computed in $O(1)$
from cumulative sums. Segments are $[s, e]$ inclusive, 0-based.

**Forward.** Define

$$
\varepsilon_t(k) = \log P(x_{0:t-1}, \text{a segment of } k \text{ starts at } t), \qquad \varepsilon_0(k) = \log \pi_k,
$$

$$
\alpha_e(k) = \log P(x_{0:e}, \text{a segment of } k \text{ ends at } e)
= \operatorname{logsum}_{d=1}^{\min(D, e+1)}\big[\varepsilon_{e-d+1}(k) + \log p_k(d) + E_k(e-d+1, e)\big],
$$

$$
\varepsilon_{e+1}(k) = \operatorname{logsum}_j\big[\alpha_e(j) + \log A_{jk}\big].
$$

**The last segment is censored.** At the end of the data we only know the final segment lasted *at least* $d$ steps,
with probability $S_k(d) = P(D_k \ge d)$:

$$
\log P(x) = \operatorname{logsum}_{k,d}\big[\varepsilon_{T-d}(k) + \log S_k(d) + E_k(T-d, T-1)\big].
$$

Forgetting the censoring (using $p_k(d)$ for the last segment) is a common bug; it biases the likelihood and the
duration estimates.

**Backward.** $\beta^*_t(k) = \log P(x_{t:T-1} \mid \text{a segment of } k \text{ starts at } t)$ sums over the
segment's possible durations (complete segments, followed by $\beta_e(k) = \operatorname{logsum}_j[\log A_{kj} + \beta^*_{e+1}(j)]$,
or the censored final segment). Two checks: $\operatorname{logsum}_k[\log\pi_k + \beta^*_0(k)]$ equals the forward
likelihood, and the code asserts both in the tests.

**Posteriors.** A complete segment $(k, s, e)$ has posterior
$\exp\big(\varepsilon_s(k) + \log p_k(e-s+1) + E_k(s,e) + \beta_e(k) - \log P(x)\big)$. Summing segments that cover $t$
gives state probabilities (done with difference arrays in $O(TDK)$); $P(\text{a segment ends at } e)$ gives change-point
probabilities; summing by duration gives the expected duration counts.

**EM.** Means and variances are weighted by the state probabilities; transitions by the expected jumps
$\sum_e \exp(\alpha_e(j) + \log A_{jk} + \beta^*_{e+1}(k) - \log P(x))$; durations either freely
(nonparametric pmf) or by matching a negative binomial's mean and variance. Viterbi replaces log-sum by max and
back-tracks (duration, previous state) pairs.

## The decisive check: an HSMM with geometric durations is an HMM

Set $p_k(d) = (1 - P_{kk})P_{kk}^{d-1}$, $A_{jk} = P_{jk}/(1 - P_{jj})$ and $D \ge T$. Then the two models define the same
distribution over sequences. `test_hsmm_with_geometric_durations_is_an_hmm` builds a 3-state Gaussian HMM in
`hmmlearn`, converts it, and checks the log-likelihood (to $10^{-8}$), the state posteriors and the Viterbi path.

## Cost and limitations

$O(TDK)$ per pass with maximum duration $D$ (an HMM is $O(TK^2)$). Durations longer than $D$ are impossible under the
model; choose $D$ comfortably above the longest regime you expect. EM finds local optima - initialise from quantiles and
compare log-likelihoods. Experiment E8 compares HSMM and HMM out of sample.
