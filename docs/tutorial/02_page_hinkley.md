# 2. The Page-Hinkley test

## Intuition

CUSUM needs the pre-change mean. Page-Hinkley replaces it with the running mean of everything seen so far and
watches the cumulative deviation from it. A tolerance $\delta$ is subtracted from every step so that, as long as
nothing changes, the cumulative sum drifts *down*. When the mean jumps up by more than $\delta$ the sum turns around
and climbs; the test fires when it has climbed more than $\lambda$ above its lowest point.

## The statistic

For an upward change:

$$
m_T = \alpha\, m_{T-1} + \big(x_T - \bar x_T - \delta\big), \qquad M_T = \min_{t \le T} m_t, \qquad
\text{alarm when } m_T - M_T > \lambda,
$$

where $\bar x_T$ is the running mean *including* $x_T$, and $\alpha \le 1$ is an optional forgetting factor
($\alpha = 1$ is the classical test; river's default is $1 - 10^{-4}$). The downward test mirrors it with
$+\delta$ and the running maximum.

## Where it comes from

Hinkley (1971) studied the likelihood-ratio test for a change in mean when the pre-change mean is estimated.
Write the CUSUM walk with reference value $k$ and known $\mu_0$:
$W_T = \sum_{t \le T}(x_t - \mu_0 - k)$; its excursion above its minimum is the CUSUM. Replace $\mu_0$ by the
current estimate and $k$ by $\delta$ and you obtain $m_T$; the alarm rule is the same "height above the running
minimum". Two consequences follow:

* before a change, $E[x_t - \bar x_t] \approx 0$, so the increments have mean $-\delta$ and $m_T$ drifts down;
* after an upward shift of size $d$, the running mean catches up only slowly (it averages over all history), so for a
  while the increments have mean about $d - \delta > 0$.

Because the running mean keeps absorbing post-change data, the post-change drift fades; a change found late may
not be found at all. That is the price of not knowing $\mu_0$, and it is why the statistics restart from scratch
after an alarm.

## Implementation and check

`detectors/page_hinkley.py` follows `river.drift.PageHinkley` step for step: the running mean is updated before the
deviation is taken, the statistics restart on the observation after an alarm, and no alarm is raised before
`min_instances` observations. `tests/test_library_parity.py::test_page_hinkley_matches_river` checks that the alarm
indices are identical for three parameter sets (including forgetting and one-sided modes).

## Assumptions and limitations

* $\delta$ and $\lambda$ are in the units of the data; there is no built-in scale estimate. In the experiments the
  data are standardised so that thresholds are comparable.
* No distributional model: robust in one sense (no likelihood to misspecify), but the false-alarm rate still depends on
  the noise distribution and on autocorrelation (E3, E4).
* For a fair comparison with other detectors, the threshold $\lambda$ is calibrated by simulation to the same ARL0.
