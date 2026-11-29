"""Common result types for online (sequential) and offline detectors."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class OnlineResult:
    """Output of a sequential detector run over a whole series.

    statistic  the monitored statistic at every time step (NaN where undefined, e.g. during warm-up)
    threshold  alarm threshold on ``statistic``
    alarms     time indices at which an alarm was raised (0-based, the observation that triggered it)
    locations  estimated start of the new regime for each alarm (same length as ``alarms``)
    extra      detector-specific arrays (e.g. upper/lower CUSUM arms, run-length summaries)
    """

    name: str
    statistic: np.ndarray
    threshold: float
    alarms: np.ndarray
    locations: np.ndarray
    extra: dict = field(default_factory=dict)

    def to_dict(self, include_series: bool = True) -> dict:
        out = {"name": self.name, "threshold": float(self.threshold), "alarms": [int(a) for a in self.alarms],
               "locations": [int(a) for a in self.locations]}
        if include_series:
            out["statistic"] = [None if not np.isfinite(v) else float(v) for v in np.asarray(self.statistic)]
        return out


@dataclass
class Segmentation:
    """Output of an offline segmentation: change points are the first index of each new segment."""

    name: str
    changepoints: np.ndarray
    cost: float = float("nan")
    extra: dict = field(default_factory=dict)

    def segments(self, n: int) -> list[tuple[int, int]]:
        edges = [0] + [int(c) for c in self.changepoints] + [int(n)]
        return [(a, b) for a, b in zip(edges[:-1], edges[1:])]


def alarms_from_statistic(stat, threshold: float, refractory: int = 1, start: int = 0,
                          two_sided: bool = False) -> np.ndarray:
    """First crossings of ``threshold`` by ``stat`` (|stat| if two_sided), at least ``refractory`` steps apart."""
    s = np.asarray(stat, dtype=float)
    if two_sided:
        s = np.abs(s)
    out, last = [], -10**12
    for t in range(max(0, start), s.size):
        if np.isfinite(s[t]) and s[t] >= threshold and t - last >= refractory:
            out.append(t)
            last = t
    return np.asarray(out, dtype=int)
