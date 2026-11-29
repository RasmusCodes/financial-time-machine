"""How detectors are scored.

Online detection (alarms arrive in time)
---------------------------------------
* Detection delay: alarm time - true change time, for the first alarm at or after the change and before the
  next change (and within ``max_delay``).
* False alarm: an alarm that cannot be matched to a change. The false-alarm *rate* is false alarms per 1,000
  observations; for a single-change stream the classical in-control quantity is the average run length to the
  first false alarm, ARL0.
* Precision = matched alarms / all alarms; recall = detected changes / all changes.

Offline segmentation (change points estimated after the fact)
------------------------------------------------------------
* Precision / recall / F1 with a tolerance margin M: an estimated change point counts as correct if it lies within
  M of a true one, with one-to-one matching (as in van den Burg & Williams 2020).
* Hausdorff distance between the two sets, and the covering metric.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def match_online(alarms, changepoints, n: int, max_delay: int | None = None) -> dict:
    """Match alarms to change points in time order. Each change is detected by its first alarm in
    [cp, min(next cp, cp + max_delay)); all other alarms are false."""
    alarms = np.sort(np.asarray(alarms, dtype=int))
    cps = np.sort(np.asarray(changepoints, dtype=int))
    bounds = list(cps) + [n]
    delays, detected = [], np.zeros(cps.size, dtype=bool)
    used = np.zeros(alarms.size, dtype=bool)
    for i, c in enumerate(cps):
        end = bounds[i + 1]
        if max_delay is not None:
            end = min(end, c + max_delay)
        hit = np.nonzero((alarms >= c) & (alarms < end) & ~used)[0]
        if hit.size:
            used[hit[0]] = True
            detected[i] = True
            delays.append(int(alarms[hit[0]] - c))
    fa = int((~used).sum())
    na = int(alarms.size)
    return {"n_alarms": na, "true_positives": int(used.sum()), "false_alarms": fa,
            "missed": int((~detected).sum()), "n_changes": int(cps.size),
            "precision": float(used.sum() / na) if na else float("nan"),
            "recall": float(detected.mean()) if cps.size else float("nan"),
            "delays": delays, "mean_delay": float(np.mean(delays)) if delays else float("nan"),
            "false_alarms_per_1000": 1000.0 * fa / max(n, 1)}


def first_alarm(alarms, start: int = 0):
    a = np.asarray(alarms, dtype=int)
    a = a[a >= start]
    return int(a[0]) if a.size else None


def match_offline(estimated, true, margin: int = 5) -> dict:
    """Precision/recall/F1 with one-to-one matching within +-margin (greedy on distance)."""
    est = sorted(int(e) for e in estimated)
    tru = sorted(int(t) for t in true)
    pairs = sorted(((abs(e - t), i, j) for i, e in enumerate(est) for j, t in enumerate(tru) if abs(e - t) <= margin))
    ue, ut = set(), set()
    tp = 0
    for _, i, j in pairs:
        if i not in ue and j not in ut:
            ue.add(i)
            ut.add(j)
            tp += 1
    p = tp / len(est) if est else (1.0 if not tru else 0.0)
    r = tp / len(tru) if tru else 1.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"tp": tp, "n_est": len(est), "n_true": len(tru), "precision": p, "recall": r, "f1": f1}


def hausdorff(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size == 0 and b.size == 0:
        return 0.0
    if a.size == 0 or b.size == 0:
        return float("inf")
    d = np.abs(a[:, None] - b[None, :])
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))


def covering(estimated, true, n: int) -> float:
    """Covering metric: weighted best Jaccard overlap of each true segment with an estimated segment."""
    def segs(cps):
        e = [0] + sorted(int(c) for c in cps) + [n]
        return [(a, b) for a, b in zip(e[:-1], e[1:]) if b > a]
    S, G = segs(estimated), segs(true)
    tot = 0.0
    for a, b in G:
        best = 0.0
        for c, d in S:
            inter = max(0, min(b, d) - max(a, c))
            union = max(b, d) - min(a, c)
            best = max(best, inter / union)
        tot += (b - a) * best
    return tot / n


def wilson_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def bootstrap_mean_ci(x, n_boot: int = 2000, level: float = 0.95, rng=None) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(rng)
    m = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    return float(np.quantile(m, (1 - level) / 2)), float(np.quantile(m, 1 - (1 - level) / 2))
