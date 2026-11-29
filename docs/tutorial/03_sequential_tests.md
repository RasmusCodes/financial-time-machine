# 3. Sequential hypothesis testing: SPRT, Shiryaev-Roberts, Shiryaev

## The sequential probability ratio test

**Problem.** Decide between $H_0: f = f_0$ and $H_1: f = f_1$, taking one observation at a time and stopping as soon
as the evidence is good enough, with error rates $\alpha = P(\text{choose } H_1 \mid H_0)$ and
$\beta = P(\text{choose } H_0 \mid H_1)$.

**Test.** With $\Lambda_n = \sum_{i \le n} s_i$, continue while $b < \Lambda_n < a$; accept $H_1$ when
$\Lambda_n \ge a$, accept $H_0$ when $\Lambda_n \le b$.

**Wald's boundaries.** Let $N$ be the stopping time and $R_1 = \{\Lambda_N \ge a\}$. On $R_1$ the likelihood of the
sample under $H_1$ is at least $e^{a}$ times that under $H_0$, so

$$
1 - \beta = P_1(R_1) = E_0\big[e^{\Lambda_N}\mathbf 1_{R_1}\big] \ge e^{a}\, P_0(R_1) = e^{a} \alpha
\;\Rightarrow\; a \le \log\frac{1-\beta}{\alpha},
$$

and symmetrically $b \ge \log\frac{\beta}{1-\alpha}$. Wald's choice uses equality:

$$
a = \log\frac{1-\beta}{\alpha}, \qquad b = \log\frac{\beta}{1-\alpha}.
$$

Because $\Lambda_N$ *overshoots* the boundary, the realised error rates are a little below the nominal ones.
Wald and Wolfowitz (1948) proved that no test with error rates $(\alpha, \beta)$ has a smaller expected sample size
under either hypothesis.

## Operating characteristic and average sample number

**Wald's identity.** For any $h$ with $E_\theta[e^{h s}] = 1$, the process $e^{h \Lambda_n}$ is a martingale, so
(ignoring overshoot) $E_\theta[e^{h\Lambda_N}] = 1$:

$$
\text{OC}(\theta)\, e^{h b} + \big(1 - \text{OC}(\theta)\big) e^{h a} = 1
\;\Rightarrow\; \text{OC}(\theta) = \frac{e^{a h} - 1}{e^{a h} - e^{b h}},
$$

where $\text{OC}(\theta) = P_\theta(\text{accept } H_0)$. For the Gaussian mean with known $\sigma$,
$s = c\,(x - m)$, $c = (\mu_1 - \mu_0)/\sigma^2$, $m = (\mu_0 + \mu_1)/2$, and
$E_\theta[e^{hs}] = \exp\big(hc(\theta - m) + h^2c^2\sigma^2/2\big) = 1$ gives

$$
h(\theta) = \frac{\mu_0 + \mu_1 - 2\theta}{\mu_1 - \mu_0}, \qquad h(\mu_0) = 1, \quad h(\mu_1) = -1 .
$$

Wald's second identity $E[\Lambda_N] = E[N]\,E[s]$ gives the average sample number

$$
\text{ASN}(\theta) = \frac{\text{OC}\,b + (1 - \text{OC})\,a}{c(\theta - m)},
\qquad \text{ASN}(m) = \frac{-ab}{c^2\sigma^2}.
$$

**Without the overshoot approximation.** `sprt_markov` discretises the continuation region $(b, a)$ into cells,
computes the probability of moving between cells or jumping across a boundary (normal-CDF differences, as for CUSUM's
ARL), and solves $(I - Q)N = \mathbf 1$ and $(I - Q)p = r_0$ for the exact expected sample size and acceptance
probability. The figure compares the two: Wald's ASN is biased down by a few observations (the overshoot), the OC is
close.

![SPRT paths and operating characteristics](../figures/tutorial_sprt.png)

## From testing to detection: CUSUM, Shiryaev-Roberts, Shiryaev

A *test* stops once. A *detector* must keep watching. Page's original construction of CUSUM is a sequence of SPRTs
with the lower boundary at 0: whenever the evidence for "changed" falls to zero, restart. That is exactly
$S_t = \max(0, S_{t-1} + s_t)$.

**Shiryaev's Bayesian procedure.** Put a geometric prior on the change time, $P(\tau = k) = \rho(1-\rho)^{k-1}$, and
track the posterior probability that the change has already happened, $\pi_n = P(\tau \le n \mid x_{1:n})$. Before
seeing $x_n$, the probability is $q = \pi_{n-1} + (1 - \pi_{n-1})\rho$ (it had happened, or happens now). Bayes' rule
with $L_n = f_1(x_n)/f_0(x_n)$:

$$
\pi_n = \frac{q L_n}{q L_n + (1 - q)}.
$$

Alarm when $\pi_n$ crosses a threshold. Shiryaev (1963) showed this minimises the expected delay plus a cost of false
alarms. The code works with the log-odds to avoid overflow.

**Shiryaev-Roberts.** Letting $\rho \to 0$ and rescaling the odds gives $R_n = (1 + R_{n-1}) L_n$, i.e.
$R_n = \sum_{k \le n} \prod_{i=k}^n L_i$ - a *sum* over candidate change times where CUSUM takes the *max*. It is
optimal for the stationary average delay (Pollak 1985) and is computed in logs with `logaddexp`.

## Assumptions and limitations

All three need $f_0$ and $f_1$ fully specified. In the experiments they are run as *oracles* (true pre-change
parameters, design shift 1) to show the best achievable delay; the self-starting CUSUM, GLR and BOCPD are the
practical versions that do not need the parameters.
