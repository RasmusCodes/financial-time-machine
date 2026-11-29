# 1. CUSUM

## Intuition

Watch a stream one observation at a time and keep a running score of evidence for "the distribution has changed".
Each observation adds its log-likelihood ratio $s_t$: positive if it is more likely after a change, negative if
more likely before. Before a change the score drifts down; after a change it drifts up. CUSUM forgets negative
evidence - it never lets the score go below zero - and raises an alarm when the score climbs above a threshold.

## Derivation

Suppose the change happened at an unknown time $k$. The log-likelihood ratio of "change at $k$" against
"no change" for the data $x_{1:t}$ is

$$
\Lambda_t(k) = \log \frac{\prod_{i<k} f_0(x_i) \prod_{i \ge k} f_1(x_i)}{\prod_{i \le t} f_0(x_i)} = \sum_{i=k}^{t} s_i .
$$

The generalised likelihood ratio maximises over the unknown $k$ (allowing "no change yet", which has value 0):

$$
S_t = \max\Big(0, \max_{1 \le k \le t} \sum_{i=k}^{t} s_i\Big).
$$

This maximum satisfies a one-line recursion. Split the sum at $t$:
$\max_k \sum_{i=k}^{t} s_i = s_t + \max\big(0, \max_{k \le t-1} \sum_{i=k}^{t-1} s_i\big) = s_t + S_{t-1}$, so

$$
\boxed{S_t = \max(0, S_{t-1} + s_t), \qquad S_0 = 0, \qquad \text{alarm when } S_t \ge h.}
$$

Equivalently, with the random walk $W_t = \sum_{i \le t} s_i$, $S_t = W_t - \min_{j \le t} W_j$ (with $W_0 = 0$): the
height of the walk above its running minimum. The maximising $k$ is the step after the walk last touched its
minimum, i.e. the step after $S$ was last zero - that is the change-time estimate the code returns.

![CUSUM as a reflected random walk](../figures/tutorial_cusum_walk.png)

### Gaussian mean shift: the tabular form

For $x \sim N(\mu, \sigma^2)$ with a shift from $\mu_0$ to $\mu_1$,
$s_t = \frac{\mu_1 - \mu_0}{\sigma^2}\big(x_t - \frac{\mu_0 + \mu_1}{2}\big)$. With $z_t = (x_t - \mu_0)/\sigma$ and
$\delta = (\mu_1 - \mu_0)/\sigma$, $s_t = \delta (z_t - \delta/2)$. Dividing the recursion by $\delta > 0$ gives the
quality-control form

$$
C^+_t = \max(0, C^+_{t-1} + z_t - k), \quad C^-_t = \max(0, C^-_{t-1} - z_t - k), \quad k = \delta/2,
$$

with threshold $h$ in standard-deviation units (two arms detect increases and decreases). `cusum()` implements
this and `llr_cusum()` the general form; the test `test_tabular_cusum_equals_llr_cusum_scaled` checks they agree.

### Optimality

Lorden (1971) measures a detector by its worst-case delay given the worst history before the change, at a fixed
ARL0. Moustakides (1986) proved CUSUM minimises that criterion exactly: no procedure with the same false-alarm rate
reacts faster in the worst case. The catch is in the word *exactly*: optimality holds for the $f_1$ the score was
built for. Experiment E2 shows what happens when the true shift is half or twice the design shift.

## Average run length

Let $L$ be the number of steps to the first alarm. Its mean is the ARL - ARL0 when nothing changes, ARL1 after a
shift. Three ways to compute it, all in `detectors/cusum.py`:

**1. Siegmund's approximation.** Treat the walk as Brownian motion with drift $D = \mu - k$ per step and correct
for the overshoot over the boundary by moving it to $b = h + 1.166$:

$$
\text{ARL} \approx \frac{e^{-2Db} + 2Db - 1}{2D^2}, \qquad \text{ARL} \approx b^2 \text{ when } D = 0.
$$

**2. Brook and Evans' Markov chain (exact in the limit).** Discretise $[0, h)$ into $m$ states of width
$w = 2h/(2m-1)$: state $j$ represents $c_j = jw$ and covers $[(j-\tfrac12)w, (j+\tfrac12)w)$, and state 0 also
absorbs everything below $w/2$ because the statistic is reset at zero. From state $i$ the next value is
$c_i + z - k$ with $z \sim N(\mu, 1)$, so

$$
Q_{ij} = \Phi\big((j+\tfrac12)w - c_i + k - \mu\big) - \Phi\big((j-\tfrac12)w - c_i + k - \mu\big).
$$

Leaving the grid upwards is an alarm. The expected time to absorption from each state solves the linear system
$(I - Q)N = \mathbf{1}$ (first-step analysis: $N_i = 1 + \sum_j Q_{ij} N_j$), and the ARL is $N_0$. As $m \to \infty$
this converges to the solution of Page's integral equation.

**3. Monte Carlo.** Simulate and average.

For the two-sided scheme the arms rarely interact, and $1/\text{ARL} = 1/\text{ARL}^+ + 1/\text{ARL}^-$.

![ARL by three methods](../figures/tutorial_arl_methods.png)

Checks (`tests/test_sequential_theory.py`): the two-sided ARL0 for $k = 0.5$ is 465 at $h = 5$ and 168 at $h = 4$,
the values tabulated in quality-control texts; the out-of-control ARL for a one-sigma shift at $h = 5$ is 10.4;
Monte Carlo agrees with the Markov chain within simulation error; `h_for_arl0` inverts the ARL by root-finding.

## Self-starting CUSUM (unknown parameters)

Real series do not come with a known $\mu_0$ and $\sigma$. Plugging in estimates from a training window makes the
false-alarm rate depend on the estimation error. Hawkins (1987) removes the dependence. After $n$ observations with
mean $\bar x_n$ and standard deviation $s_n$, the next observation satisfies, under no change,

$$
T_{n+1} = \frac{x_{n+1} - \bar x_n}{s_n \sqrt{1 + 1/n}} \sim t_{n-1},
$$

because $x_{n+1} - \bar x_n \sim N(0, \sigma^2(1 + 1/n))$ is independent of $s_n^2 \sim \sigma^2 \chi^2_{n-1}/(n-1)$.
The probability integral transform then gives an exactly standard normal score

$$
u_{n+1} = \Phi^{-1}\big(F_{t_{n-1}}(T_{n+1})\big),
$$

and the $u$'s are independent (a classical result for these recursive residuals). Feed them to the tabular CUSUM and
the ARL formulas above hold exactly. Only past data enter $u_{n+1}$, so the transform is point-in-time safe. After
an alarm the monitor restarts the baseline at the estimated change point.

![Hawkins scores](../figures/tutorial_self_starting_qq.png)

## Assumptions, limitations, numerics

* Independence. Positive autocorrelation makes the walk wander, and the ARL0 collapses (experiment E4 measures how
  far). Prewhitening restores it at the cost of power, because a mean shift in $x$ is a smaller shift in the residuals.
* Distribution. CUSUM on Gaussian scores is not robust to heavy tails: one large outlier adds a big step (E3).
* The design shift. $k = \delta/2$ is optimal for $\delta$; for much smaller shifts the drift $\delta - k$ is close to
  zero and detection is slow (E2, $\delta = 0.25$).
* Numerics: the recursion is two additions and a max - stable. The Markov chain uses $m \le 300$ states and a dense
  solve; the self-starting transform centres data on the first observation before accumulating moments to avoid
  cancellation, and clips probabilities before $\Phi^{-1}$.
