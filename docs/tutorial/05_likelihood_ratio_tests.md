# 5. Likelihood-ratio tests for a structural change

## The generalised likelihood ratio (one change, offline)

Fit two models: one regime for all of $x_{1:n}$, or a change after $\tau$ observations. For a Gaussian mean shift with
known $\sigma$, the maximised log-likelihoods differ by

$$
2\log\Lambda(\tau) = \frac{1}{\sigma^2}\Big[\sum_{i}(x_i - \bar x)^2 - \sum_{i \le \tau}(x_i - \bar x_1)^2 - \sum_{i > \tau}(x_i - \bar x_2)^2\Big]
= \frac{\tau(n - \tau)}{n}\,\frac{(\bar x_1 - \bar x_2)^2}{\sigma^2}
$$

(the middle step is the between-group sum of squares of a one-way ANOVA). With $\sigma$ unknown and common,
$2\log\Lambda(\tau) = n\log\big(\hat\sigma_0^2/\hat\sigma_1^2(\tau)\big)$ with maximum-likelihood variances; for a
change in variance with known mean, $n\log\hat\sigma^2 - \tau\log\hat\sigma_1^2 - (n-\tau)\log\hat\sigma_2^2$.
All profiles are computed for every $\tau$ in $O(n)$ from cumulative sums (`mean_change_profile`,
`var_change_profile`, `meanvar_change_profile`).

## Why the maximum is not chi-square

For a *fixed* $\tau$, $2\log\Lambda(\tau) \sim \chi^2_1$ under no change. But the test uses
$\max_\tau 2\log\Lambda(\tau)$, a maximum over many correlated chi-squares. Write $u = \tau/n$ and the partial-sum
process $S_{\lfloor un \rfloor} = \sum_{i \le un}(x_i - \mu)$. Under no change

$$
\frac{S_{\lfloor un \rfloor} - u S_n}{\sigma\sqrt n} \Rightarrow B(u), \qquad
2\log\Lambda(un) \Rightarrow \frac{B(u)^2}{u(1-u)},
$$

where $B$ is a Brownian bridge. The supremum of $B(u)^2/(u(1-u))$ over $(0, 1)$ is infinite (the law of the iterated
logarithm at the ends), so two remedies are used:

1. **Trimming** ($u \in [\pi_0, 1 - \pi_0]$): Andrews (1993) tabulated the distribution of
   $\sup \|B(u)\|^2/(u(1-u))$ for $q$ parameters. `andrews_critical_values` simulates it from Gaussian random walks;
   for $q = 1$ and 15% trimming it reproduces his 10%/5% critical values (7.12 and 8.68) within simulation error.
   The naive $\chi^2_1$ 95% point, 3.84, would reject far too often (figure, right panel).
2. **No weighting**: $\max_k |S_k - (k/n)S_n|/(\sigma\sqrt n) \Rightarrow \sup|B(u)|$, which has Kolmogorov's
   distribution, $P(\sup|B| > b) = 2\sum_{j \ge 1}(-1)^{j-1}e^{-2j^2b^2}$ (`scipy.stats.kstwobign`). The discrete
   maximum over $n$ points sits below the continuous supremum, so in finite samples the test is slightly conservative
   (the standard correction shifts the boundary by $0.5826/\sqrt n$; tested).

For small samples the code reports a Monte Carlo p-value under the Gaussian null instead (`single_change_test`):
the unknown-variance statistics are pivotal, so this p-value is exact up to simulation error.

![LR profile and its null distribution](../figures/tutorial_lr_profile.png)

## Regression: Chow and Quandt-Andrews

For $y = X\beta + \varepsilon$ with $q$ coefficients, a break in all coefficients after $\tau$:

$$
F(\tau) = \frac{(\text{RSS}_{\text{pooled}} - \text{RSS}_1 - \text{RSS}_2)/q}{(\text{RSS}_1 + \text{RSS}_2)/(n - 2q)} .
$$

With $\tau$ known (Chow 1960), $F \sim F_{q, n-2q}$ under Gaussian errors; the test equals the $F$ test on a
regression with interaction dummies (`test_chow_matches_dummy_regression_f`). With $\tau$ unknown, the sup-F statistic
needs Andrews' critical values, exactly as above.

## OLS-CUSUM (Ploberger and Kraemer 1992)

Cumulate the full-sample OLS residuals: $B(t) = \sum_{s \le t} e_s/\sqrt{n\hat\sigma^2} \Rightarrow$ Brownian bridge.
`ols_cusum_test` matches `statsmodels.stats.diagnostic.breaks_cusumolsresid` to twelve digits for both of its degrees-
of-freedom conventions.

## Online: the window-limited GLR

When the post-change mean is unknown, maximise the CUSUM log-likelihood ratio over it as well. For standardised data
($\mu_0 = 0, \sigma = 1$) and a change after $k$ points, the best post-change mean is the mean of $z_{k+1:t}$, and

$$
g_t = \max_{t - W \le k < t} \frac{(S_t - S_k)^2}{2(t - k)}, \qquad S_t = \sum_{i \le t} z_i .
$$

Restricting $k$ to a window keeps each step $O(W)$ (Willsky and Jones 1976; Lai 1995 shows the window loses little if
it is long enough). Unlike CUSUM it does not need the shift size, which is why it wins at small shifts in E2.

## Assumptions and limitations

* Gaussian errors for exact small-sample $F$ distributions; the Brownian-bridge limits need only finite variance and
  weak dependence, but autocorrelation changes the long-run variance and must be estimated (HAC) for valid p-values.
* These are tests of *one* change. With several, the profile of one change can miss both (a change and its reversal
  cancel); chapter 6 handles multiple changes.
