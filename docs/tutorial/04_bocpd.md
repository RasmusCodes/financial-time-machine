# 4. Bayesian online change-point detection and run-length distributions

## Intuition

Instead of a single score, keep a full probability distribution over *how long the current regime has lasted* -
the run length $r_t$. At every step each candidate regime either continues (its run length grows by one) or ends
(a new regime starts with run length 0). New data reweight the candidates by how well each regime's model predicted
them. A change shows up as probability mass moving from long run lengths to short ones.

## The model

* Regimes are independent. Within a regime, observations are i.i.d. from a model with unknown parameters $\eta$ and
  a conjugate prior $\pi(\eta)$.
* A regime that has lasted $\ell$ observations ends with probability $H(\ell)$ (the **hazard**). A constant hazard
  $H = 1/\lambda$ means geometric regime lengths with mean $\lambda$.

**Indexing.** In this code $r_t$ is the number of observations *before* $x_t$ that belong to $x_t$'s regime, so
$r_t = 0$ means $x_t$ opens a new regime.

## The recursion

By the law of total probability over the previous run length,

$$
P(r_t, x_{1:t}) = \sum_{r_{t-1}} \underbrace{p(x_t \mid r_t, x^{(r_t)})}_{\text{predictive}}\;
\underbrace{P(r_t \mid r_{t-1})}_{\text{hazard}}\; P(r_{t-1}, x_{1:t-1}),
$$

where $x^{(r)}$ are the last $r$ observations. Only two transitions are possible:

$$
\begin{aligned}
P(r_t = r_{t-1} + 1, x_{1:t}) &= P(r_{t-1}, x_{1:t-1})\,\big(1 - H(r_{t-1}+1)\big)\; p\big(x_t \mid x^{(r_{t-1}+1)}\big) && \text{(growth)} \\
P(r_t = 0, x_{1:t}) &= \Big[\textstyle\sum_{r_{t-1}} P(r_{t-1}, x_{1:t-1})\, H(r_{t-1}+1)\Big]\; p_0(x_t) && \text{(change)}
\end{aligned}
$$

with $p_0$ the prior predictive. Dividing by the sum gives the **run-length posterior** $P(r_t \mid x_{1:t})$, and
the normaliser is the one-step predictive density

$$
p(x_t \mid x_{1:t-1}) = \sum_{r_t} P(r_t, x_{1:t}) \big/ P(x_{1:t-1}),
$$

whose logarithms add up to the **model evidence** $\log p(x_{1:T})$ - used to choose the hazard and prior on a
training window (type-II maximum likelihood, `select_hazard_by_evidence`).

Each candidate regime is summarised by its posterior sufficient statistics, updated in $O(1)$, so a step costs
$O(\text{number of candidate run lengths})$. Candidates with posterior below $10^{-10}$ are pruned.

## Conjugate predictive distributions (`detectors/models.py`)

**Normal with unknown mean and variance.** Prior $\mu \mid \sigma^2 \sim N(\mu_0, \sigma^2/\kappa_0)$,
$\sigma^2 \sim \text{Inv-Gamma}(\alpha_0, \beta_0)$. Adding one observation $x$:

$$
\kappa' = \kappa + 1,\quad \mu' = \frac{\kappa\mu + x}{\kappa + 1},\quad \alpha' = \alpha + \tfrac12,\quad
\beta' = \beta + \frac{\kappa (x - \mu)^2}{2(\kappa + 1)} .
$$

*Derivation of the predictive.* Given $\sigma^2$, $x \mid \sigma^2 \sim N(\mu, \sigma^2(1 + 1/\kappa))$. Integrating
$\sigma^2$ against its inverse-gamma posterior,

$$
p(x) = \int N\big(x; \mu, \sigma^2\tfrac{\kappa+1}{\kappa}\big)\,\text{IG}(\sigma^2; \alpha, \beta)\,d\sigma^2
\propto \Big(\beta + \frac{\kappa(x-\mu)^2}{2(\kappa+1)}\Big)^{-(\alpha + 1/2)},
$$

which is a Student-$t$ with $2\alpha$ degrees of freedom, location $\mu$ and squared scale
$\beta(\kappa+1)/(\alpha\kappa)$. The heavy tails of the predictive are what makes BOCPD tolerate a single unusual
point better than a Gaussian plug-in: with few observations in a regime, the variance itself is uncertain.

**Variance with known mean** ($x \sim N(m, \sigma^2)$, $\sigma^2 \sim \text{IG}(\alpha, \beta)$): $\alpha' = \alpha + 1/2$,
$\beta' = \beta + (x-m)^2/2$, predictive $t_{2\alpha}(m, \beta/\alpha)$. Used for volatility regimes of returns.

**Regression** $y = z^\top\beta + \varepsilon$ with a Normal-Inverse-Gamma prior: one observation is a
recursive-least-squares step. With $q = 1 + z^\top V z$, gain $k = Vz/q$ and prediction error $e = y - z^\top m$:
$m' = m + ke$, $V' = V - k z^\top V$, $\alpha' = \alpha + 1/2$, $\beta' = \beta + e^2/(2q)$; predictive
$t_{2\alpha}(z^\top m, (\beta/\alpha) q)$. Used for changing betas and for AR(1) regimes ($z = (1, y_{t-1})$).

**Covariance** of a zero-mean $d$-vector with an Inverse-Wishart prior $\text{IW}(\nu, \Psi)$: $\nu' = \nu + 1$,
$\Psi' = \Psi + xx^\top$; predictive multivariate $t_{\nu - d + 1}(0, \Psi/(\nu-d+1))$. Used for correlation breaks.

Each model's closed-form segment marginal likelihood (needed in chapter 7) equals the product of its sequential
predictives; `test_closed_form_segment_marginal_equals_chain_rule` checks this.

## The quantities reported

* $P(r_t \mid x_{1:t})$: the full run-length distribution (the heat map below).
* $P(r_t = 0 \mid x_{1:t})$: probability that $x_t$ starts a regime.
* $P(r_t < w \mid x_{1:t})$: probability that a change happened in the last $w$ steps - **the alarm statistic**. The
  location estimate is $t - \arg\max_{r < w} P(r_t = r)$.
* Fixed-lag smoothing for free: $P(\text{regime started at } s \mid x_{1:t}) = P(r_t = t - s \mid x_{1:t})$.
* Predictive mean and variance of the next observation (mixture over run lengths) - used as a volatility forecast in R2.

![Run-length posterior](../figures/tutorial_bocpd_run_length.png)

### A subtlety in the original paper's indexing

Adams and MacKay evaluate $x_t$ under the predictive of $r_{t-1}$ *before* the transition. In that bookkeeping,
$P(r_t = 0, x_{1:t}) = H \cdot P(x_{1:t})$ for a constant hazard, so $P(r_t = 0 \mid x_{1:t}) = H$ at every step: the
change probability is flat and carries no information. Several implementations plot it anyway. With the indexing
used here, $r_t = 0$ is scored with the prior predictive $p_0(x_t)$, and $P(r_t = 0 \mid x_{1:t})$ responds to the
data (`test_bocpd_cp_probability_is_informative`). Even so, one observation cannot distinguish an outlier from a new
regime; that is why the alarm statistic sums the last $w$ run lengths.

## Exactness check

For a short series, enumerate all $2^{T-1}$ segmentations, weight each by its prior (product of $g(\ell)$ for completed
regimes and the survival $S(\ell) = P(L \ge \ell)$ for the last, censored one) times its marginal likelihood, and
read off the posterior of the start of the last regime. It must equal BOCPD's run-length posterior exactly -
`test_bocpd_run_length_posterior_matches_enumeration` checks every time step for three models, and the evidence
equals that of Fearnhead's recursion (chapter 7).

![BOCPD equals enumeration](../figures/tutorial_bocpd_vs_enumeration.png)

## Assumptions, limitations, numerics

* All arithmetic is in logs with log-sum-exp; probabilities of $10^{-300}$ are routine.
* Without pruning the cost grows quadratically with $T$; pruning at $10^{-10}$ changes the posterior by less than
  $10^{-6}$ in the tests. The experiments additionally cap the number of run lengths kept (400-600).
* Within a regime the model assumes independence. Persistent series (volatility, spreads) need the AR(1) regression
  model, otherwise the filter cuts slow drifts into many short regimes.
* **Masking.** A regime that has absorbed outliers has an inflated variance, which makes the next genuine shift look
  like noise for a while. In the report, NVIDIA's 2023 gross-margin rise is flagged three quarters late for this reason.
* The hazard and the prior matter (E4 quantifies how much); choose them on training data only.
