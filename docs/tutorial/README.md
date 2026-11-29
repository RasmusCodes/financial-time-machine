# A mathematical tutorial on structural-change detection

Each chapter follows the same pattern: the intuition, the derivation step by step, where the code lives, how it is
checked (against brute force, an exact result, or a production library), assumptions and numerical issues, and a
synthetic example whose answer is known. Figures are produced by `scripts/make_figures.py` and show the
intermediate quantities, not just the output.

| Chapter | Topic | Code | Checked against |
|---|---|---|---|
| [1](01_cusum.md) | CUSUM, average run length, self-starting CUSUM | `detectors/cusum.py` | exact Markov-chain ARL, Monte Carlo, published ARL values |
| [2](02_page_hinkley.md) | Page-Hinkley test | `detectors/page_hinkley.py` | `river.drift.PageHinkley` (identical alarms) |
| [3](03_sequential_tests.md) | SPRT, operating characteristics, Shiryaev-Roberts, Shiryaev | `detectors/sequential.py` | exact absorption probabilities, simulation |
| [4](04_bocpd.md) | Bayesian online change-point detection and run-length distributions | `detectors/bocpd.py`, `models.py` | enumeration of every segmentation |
| [5](05_likelihood_ratio_tests.md) | Likelihood-ratio tests: GLR, CUSUM-KS, Chow, sup-F, OLS-CUSUM | `detectors/lrt.py` | Kolmogorov distribution, Andrews (1993), `statsmodels` |
| [6](06_segmentation.md) | Gaussian change-point models and multiple change-point segmentation | `detectors/segmentation.py` | `ruptures` (identical segmentations) |
| [7](07_bayesian_segmentation.md) | Exact Bayesian segmentation (Fearnhead) | `detectors/bayes_offline.py` | enumeration of every segmentation |
| [8](08_hsmm.md) | Hidden semi-Markov models | `detectors/hsmm.py` | `hmmlearn` (identical likelihood, posteriors, Viterbi path) |
| [9](09_financial_practice.md) | Using all of this on financial data | `monitor.py`, `alerts.py`, `data/` | real-data experiments R1-R3 |

## Notation

* $x_1, \dots, x_T$ observations; $x_{a:b}$ the block $x_a, \dots, x_b$.
* A **change point** $\tau$ is the first index of a new regime: $x_{1:\tau-1}$ follows $f_0$, $x_{\tau:T}$ follows $f_1$.
  (In code, indices are 0-based and a change point is the first index of the new segment.)
* $s_t = \log \dfrac{f_1(x_t)}{f_0(x_t)}$ the log-likelihood ratio of one observation.
* ARL0: average run length to a false alarm when nothing changes. SADD/CED: average delay after a change.
* $\phi$, $\Phi$: standard normal density and distribution function.
