# 7. Exact Bayesian segmentation (Fearnhead 2006)

## From filtering to smoothing

BOCPD answers "given the data so far, when did the current regime start?" Looking back at a finished history we want
"given *all* the data, where are the changes?" - the smoothed posterior. For the same product-partition model there is
an exact $O(n^2)$ answer.

## The model

* Regime lengths $\ell$ have prior pmf $g(\ell)$ (geometric: $g(\ell) = p(1-p)^{\ell-1}$); the last regime is censored,
  with probability $S(\ell) = P(L \ge \ell)$.
* Segment $x_{a:b-1}$ (0-based, $b$ exclusive) has closed-form marginal likelihood $P(a, b)$. For the
  Normal-Inverse-Gamma model with $n$ points, sum $S_1$ and sum of squares $S_2$:

$$
\log P = \log\Gamma(\alpha_n) - \log\Gamma(\alpha_0) + \alpha_0\log\beta_0 - \alpha_n\log\beta_n
+ \tfrac12\log\frac{\kappa_0}{\kappa_n} - \frac n2\log 2\pi,
$$

$$
\kappa_n = \kappa_0 + n,\quad \alpha_n = \alpha_0 + \tfrac n2,\quad
\beta_n = \beta_0 + \tfrac12\Big(S_2 - \frac{S_1^2}{n}\Big) + \frac{\kappa_0 n(\bar x - \mu_0)^2}{2\kappa_n}.
$$

*Derivation:* multiply the Gaussian likelihood by the prior and integrate $\mu$ (a Gaussian integral giving the factor
$\sqrt{\kappa_0/\kappa_n}$ and the $\kappa_0 n (\bar x - \mu_0)^2/(2\kappa_n)$ term) and then $\sigma^2$ (an inverse-gamma
integral giving the gamma-function ratio). The whole matrix $P(a, b)$ is built from cumulative sums.

## Recursions

**Backward.** $Q(a) = P(\text{data from } a \text{ to the end} \mid \text{a regime starts at } a)$, $Q(n) = 1$:

$$
Q(a) = \sum_{b = a+1}^{n-1} P(a, b)\, g(b - a)\, Q(b) \;+\; P(a, n)\, S(n - a).
$$

Each term is "the regime starting at $a$ ends just before $b$, and everything after $b$ is explained by $Q(b)$", plus
"the regime runs to the end". The evidence is $p(x) = Q(0)$.

**Forward.** $F(b) = P(x_{0:b-1}, \text{a regime starts at } b)$, $F(0) = 1$:
$F(b) = \sum_{a<b} F(a)\, P(a, b)\, g(b-a)$.

**Posterior change probabilities.** Given a regime starts at $i$, the data before and after are independent under the
product-partition model, so

$$
P(\text{a regime starts at } i \mid x) = \frac{F(i)\,Q(i)}{Q(0)} .
$$

**Sampling.** Starting at $a = 0$, draw the end of the current regime with probabilities proportional to
$P(a, b)g(b-a)Q(b)$, or "to the end" with $P(a,n)S(n-a)$; repeat from $b$. Each draw is an exact sample from the
posterior over segmentations. A count-indexed forward recursion gives the posterior of the number of changes, and a
max-product version gives the MAP segmentation (used as the hindsight segmentation in the monitor).

![Fearnhead posterior](../figures/tutorial_fearnhead.png)

## Checks

* `test_fearnhead_matches_enumeration`: change probabilities and evidence equal the brute-force sums over all
  $2^{n-1}$ segmentations (to $10^{-12}$).
* `test_bocpd_evidence_equals_fearnhead_evidence`: the same model filtered online (BOCPD) and smoothed offline gives the
  same $\log p(x)$ - two very different recursions, one number.

## Limitations

$O(n^2)$ memory for $P(a, b)$ - fine for quarterly fundamentals and up to a few thousand points. Fearnhead's paper
also gives an $O(n)$ approximate version with resampling; not needed here.
