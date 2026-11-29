# 6. Gaussian change-point models and multiple change-point segmentation

## The penalised-likelihood problem

Choose change points $0 = c_0 < c_1 < \dots < c_m < c_{m+1} = n$ to minimise

$$
\sum_{j=0}^{m} \mathcal C\big(x_{c_j+1 : c_{j+1}}\big) + \beta m,
$$

where $\mathcal C$ is twice the negative maximised log-likelihood of a segment (up to constants that are the same for
every segmentation) and $\beta$ the price of one extra change.

## Segment costs (Gaussian models)

For a segment of $n_s$ points with sum $S_1$ and sum of squares $S_2$ (both from cumulative sums, so each cost is
$O(1)$):

| Model | $-2\log L$ up to constants | Cost used |
|---|---|---|
| mean shifts, known $\sigma^2$ | $\sum (x - \bar x)^2/\sigma^2$ | $(S_2 - S_1^2/n_s)/\sigma^2$ |
| variance shifts, known mean $m$ | $n_s\log\hat\sigma^2 + n_s$ | $n_s \log\big(\sum(x-m)^2/n_s\big)$ |
| mean and variance | $n_s\log\hat\sigma^2 + n_s$ | $n_s\log\big((S_2 - S_1^2/n_s)/n_s\big)$ |
| regression $y \sim X\beta$ | $n_s\log(\text{RSS}/n_s) + n_s$ | from cumulative $X^\top X$, $X^\top y$, $y^\top y$ |

The $+n_s$ terms add up to $n$ for every segmentation and drop out. For the mean-and-variance cost a constant segment
has $\hat\sigma^2 = 0$ and cost $-\infty$; the code floors the variance (or adds a small constant, as ruptures does).

## Optimal partitioning (exact, $O(n^2)$)

Let $F(t)$ be the optimal value for $x_{1:t}$, with $F(0) = -\beta$. The last segment of the optimal segmentation of
$x_{1:t}$ starts after some $s$, and the rest must be optimal for $x_{1:s}$ (Bellman's principle), so

$$
F(t) = \min_{0 \le s < t}\big[F(s) + \mathcal C(x_{s+1:t}) + \beta\big].
$$

Back-tracking the minimisers recovers the change points (Jackson et al. 2005).

## PELT: pruning that keeps exactness

Killick, Fearnhead and Eckley (2012). Suppose there is a $K$ with
$\mathcal C(x_{s+1:t}) + \mathcal C(x_{t+1:T}) + K \le \mathcal C(x_{s+1:T})$ for all $s < t < T$ - adding a change
never increases the cost by more than $K$. For these log-likelihood costs, $K = 0$ (splitting a segment and refitting
each half can only increase the likelihood). Then:

> if $F(s) + \mathcal C(x_{s+1:t}) + K \ge F(t)$, then $s$ can never be the last change before any future $T > t$.

*Proof.* For $T > t$:
$F(s) + \mathcal C(x_{s+1:T}) + \beta \ge F(s) + \mathcal C(x_{s+1:t}) + \mathcal C(x_{t+1:T}) + K + \beta
\ge F(t) + \mathcal C(x_{t+1:T}) + \beta$, so starting the last segment after $t$ is at least as good as after $s$. $\square$

So such $s$ are deleted from the candidate set permanently. The solution is identical to optimal partitioning
(`test_pelt_equals_optimal_partitioning`), and when changes keep occurring as $n$ grows the candidate set stays bounded,
giving expected $O(n)$ cost. The figure shows the candidate set collapsing at every change.

![PELT pruning and the cost-versus-k curve](../figures/tutorial_pelt.png)

## Binary segmentation and segment neighbourhood

* **Binary segmentation** (Scott and Knott 1974): find the single split that lowers the cost most; if the saving
  exceeds $\beta$, accept it and recurse on both halves. $O(n \log n)$, greedy, can miss changes that cancel when
  seen in one window.
* **Segment neighbourhood** (Auger and Lawrence 1989): dynamic programming over the number of changes,
  $D_k(t) = \min_s [D_{k-1}(s) + \mathcal C(x_{s+1:t})]$, giving the optimal segmentation for every
  $k = 0, \dots, k_{\max}$ and the cost-versus-$k$ curve (an "elbow" plot) in $O(k_{\max} n^2)$.

All three match `ruptures` exactly on the test signals (Pelt with `l2` and `normal` costs, Dynp, Binseg).

## Choosing the penalty

The Bayesian information criterion approximates the log marginal likelihood by the maximised log-likelihood minus
$\tfrac{p}{2}\log n$ per parameter. A change point adds the parameters that change ($p$) and its location (one more),
so on the $-2\log L$ scale $\beta_{\text{BIC}} = (p + 1)\log n$ (`penalty("bic", n, p)`). AIC uses $2(p+1)$ and
Hannan-Quinn $2(p+1)\log\log n$. BIC is consistent for the number of changes under i.i.d. noise; with heavy tails or
autocorrelation it over-segments (E5 measures how much).

## Assumptions and limitations

* Offline: every method here uses all the data, including observations after each change. That is fine for the
  hindsight view, and it is the wrong tool for "would I have known at the time" - see BOCPD and the time-machine replay.
* The noise scale must be known or estimated; the code uses the MAD of first differences, which is robust to the level
  shifts being searched for.
* Minimum segment length guards against fitting single outliers as segments.
