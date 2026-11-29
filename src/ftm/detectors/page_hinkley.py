"""Page-Hinkley test (Page 1954; Hinkley 1971), the streaming form used in drift detection.

For an upward change in mean, accumulate deviations from the running mean, minus a tolerance delta:

    m_T = alpha * m_{T-1} + (x_T - xbar_T - delta),   M_T = min_{t <= T} m_t,   alarm when m_T - M_T > lambda.

Read it as a CUSUM in which the unknown pre-change mean is replaced by the running mean xbar_T (which includes
x_T) and the reference value k is replaced by delta. Before a change the increments have mean about -delta, so
m_T drifts down and m_T - M_T stays small; after an upward shift of size d > delta the increments have mean
about d - delta > 0 and m_T climbs away from its running minimum. The downward test is the mirror image.
``alpha`` < 1 adds forgetting (river's default 1 - 1e-4); alpha = 1 is the classical test.

This implementation follows river.drift.PageHinkley step for step (tests compare alarm indices exactly): the
statistics restart from scratch on the observation after an alarm, and no alarm is raised before
``min_instances`` observations.
"""
from __future__ import annotations

import numpy as np

from .base import OnlineResult


class PageHinkley:
    def __init__(self, delta: float = 0.005, threshold: float = 50.0, alpha: float = 1.0, min_instances: int = 30,
                 mode: str = "both"):
        if mode not in ("up", "down", "both"):
            raise ValueError("mode must be 'up', 'down' or 'both'")
        self.delta, self.threshold, self.alpha = float(delta), float(threshold), float(alpha)
        self.min_instances, self.mode = int(min_instances), mode
        self._reset()
        self.drift_detected = False

    def _reset(self):
        self.n = 0
        self.mean = 0.0
        self.sum_up = 0.0
        self.sum_down = 0.0
        self.min_up = np.inf
        self.max_down = -np.inf
        self.start = None

    def update(self, x: float) -> tuple[float, float]:
        """Process one observation; returns (upward statistic, downward statistic)."""
        if self.drift_detected:
            self._reset()
            self.drift_detected = False
        self.n += 1
        self.mean += (x - self.mean) / self.n
        dev = x - self.mean
        self.sum_up = self.alpha * self.sum_up + dev - self.delta
        self.sum_down = self.alpha * self.sum_down + dev + self.delta
        self.min_up = min(self.min_up, self.sum_up)
        self.max_down = max(self.max_down, self.sum_down)
        t_up = self.sum_up - self.min_up
        t_down = self.max_down - self.sum_down
        if self.n >= self.min_instances:
            if self.mode == "up":
                self.drift_detected = t_up > self.threshold
            elif self.mode == "down":
                self.drift_detected = t_down > self.threshold
            else:
                self.drift_detected = t_up > self.threshold or t_down > self.threshold
        return t_up, t_down


def page_hinkley(x, delta: float = 0.005, threshold: float = 50.0, alpha: float = 1.0, min_instances: int = 30,
                 mode: str = "both") -> OnlineResult:
    """Run the test over a series. The change location of an alarm is the time the triggering arm hit its extreme."""
    x = np.asarray(x, dtype=float)
    ph = PageHinkley(delta, threshold, alpha, min_instances, mode)
    T = x.size
    up = np.zeros(T)
    down = np.zeros(T)
    alarms, locs = [], []
    seg_start = 0
    argmin_up = argmax_down = 0
    for t in range(T):
        if ph.drift_detected:
            seg_start = t
        before_min, before_max = ph.min_up, ph.max_down
        if ph.drift_detected or ph.n == 0:
            before_min, before_max = np.inf, -np.inf
        up[t], down[t] = ph.update(float(x[t]))
        if ph.n == 1:
            argmin_up = argmax_down = t
        else:
            if ph.min_up < before_min:
                argmin_up = t
            if ph.max_down > before_max:
                argmax_down = t
        if ph.drift_detected:
            alarms.append(t)
            use_up = up[t] > ph.threshold and (mode != "down")
            locs.append((argmin_up if use_up else argmax_down) + 1)
    stat = np.maximum(up, down) if mode == "both" else (up if mode == "up" else down)
    return OnlineResult(name="page_hinkley", statistic=stat, threshold=float(threshold),
                        alarms=np.asarray(alarms, dtype=int), locations=np.asarray(locs, dtype=int),
                        extra={"up": up, "down": down, "delta": delta})
