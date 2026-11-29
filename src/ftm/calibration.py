"""Threshold calibration: compare detectors at the same false-alarm rate.

A detector with a low threshold is fast and noisy; with a high threshold, slow and quiet. Comparing delays is
only meaningful at a matched in-control average run length (ARL0): the expected number of observations before
the first false alarm when nothing changes. ``calibrate`` finds, for any detector, the threshold whose simulated
ARL0 equals a target, using one set of null paths for every candidate threshold:

    first-passage time of threshold h on path i = first t with stat_i(t) >= h,

which is monotone in h, so a bisection on h over the same paths converges to the threshold whose mean (or
median) first-passage time hits the target. Paths are censored at ``horizon``; choose horizon >> target.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def first_passage(stat: np.ndarray, h: float, start: int = 0) -> int | None:
    s = np.asarray(stat, dtype=float)
    idx = np.nonzero(np.nan_to_num(s[start:], nan=-np.inf) >= h)[0]
    return int(idx[0] + start) if idx.size else None


def running_max_paths(stat_fn: Callable[[np.ndarray], np.ndarray], null_gen: Callable[[np.random.Generator], np.ndarray],
                      n_paths: int, rng=None, start: int = 0) -> list[np.ndarray]:
    """Running maxima of the statistic on null paths (first passage of h = first index where running max >= h)."""
    rng = np.random.default_rng(rng)
    out = []
    for _ in range(n_paths):
        s = np.asarray(stat_fn(null_gen(rng)), dtype=float)
        s = np.nan_to_num(s, nan=-np.inf)
        s[:start] = -np.inf
        out.append(np.maximum.accumulate(s))
    return out


def arl_from_paths(paths: list[np.ndarray], h: float, stat: str = "mean") -> float:
    """Mean (or median) first-passage time; censored paths count as their length (a lower bound)."""
    times = []
    for rm in paths:
        j = int(np.searchsorted(rm, h, side="left"))
        times.append(j + 1 if j < rm.size else rm.size)
    t = np.asarray(times, dtype=float)
    return float(np.median(t) if stat == "median" else t.mean())


def calibrate(paths: list[np.ndarray], target_arl: float, lo: float, hi: float, stat: str = "mean",
              iters: int = 60) -> float:
    """Bisection for the threshold whose ARL0 on the given null paths equals ``target_arl``."""
    f_lo, f_hi = arl_from_paths(paths, lo, stat), arl_from_paths(paths, hi, stat)
    if not (f_lo <= target_arl <= f_hi):
        raise ValueError(f"target ARL {target_arl} outside [{f_lo:.1f}, {f_hi:.1f}] for thresholds [{lo}, {hi}]")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if arl_from_paths(paths, mid, stat) < target_arl:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
