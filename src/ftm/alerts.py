"""Alert rules: separating statistical anomalies from economically meaningful changes.

A detector alarm says "the data no longer look like the old regime". That is a statistical statement. Whether it
matters economically is a second, separate question, answered with three checks made only with data available
at the time of the decision:

1. Magnitude: |mean after - mean before| >= the metric's materiality threshold (config/metrics.yaml; e.g. 2 pp of
   gross margin, 10 pp of revenue growth, a 30% change in volatility).
2. Persistence: the new regime has lasted at least ``persistence`` observations (2 quarters, 8 weeks, ...). Until
   then the alert is "pending".
3. Robustness: the shift survives replacing means by medians (half the materiality or more). A shift that exists
   in the means but not in the medians is carried by one or two extreme observations.

Labels
------
economically_meaningful   all three hold
statistical_anomaly       the alarm fired but the change is too small, not persistent (it reverted), or
                          driven by outliers
pending                   too few observations since the change to judge persistence
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

MEANINGFUL = "economically_meaningful"
ANOMALY = "statistical_anomaly"
PENDING = "pending"

ALERT_TEXT = {
    "revenue_growth_shift": "Revenue growth changed",
    "gross_margin_shift": "Gross margin changed",
    "operating_margin_shift": "Operating margin changed",
    "capex_shift": "Capital intensity changed",
    "cash_conversion_shift": "Cash conversion changed",
    "inventory_shift": "Inventory days changed",
    "order_growth_shift": "Order growth changed",
    "shipment_shift": "Shipments changed",
    "pricing_shift": "Pricing changed",
    "customer_concentration_shift": "Customer concentration changed",
    "volatility_shift": "Volatility regime shifted",
    "volume_shift": "Trading activity shifted",
    "correlation_break": "Correlation structure broke",
    "relationship_break": "A previously stable relationship changed",
    "credit_spread_shift": "Credit spreads shifted",
}


@dataclass
class Classification:
    label: str
    direction: str                     # "up" / "down"
    assessment: str                    # "deterioration" / "improvement" / "shift"
    magnitude: float
    materiality: float
    persistent: bool
    robust: bool
    reverted: bool
    reasons: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def classify(before, after, materiality: float, persistence: int, bad_direction: str | None,
             magnitude: float | None = None, robust_magnitude: float | None = None,
             check_reversion: bool = True) -> Classification:
    """Classify a change from the observations before and after it (only those known at decision time).

    For mean-type metrics ``magnitude`` defaults to mean(after) - mean(before) and ``robust_magnitude`` to the
    difference of medians; correlation/beta metrics pass their own magnitudes.
    """
    b = np.asarray(before, dtype=float)
    a = np.asarray(after, dtype=float)
    b, a = b[np.isfinite(b)], a[np.isfinite(a)]
    if magnitude is None:
        magnitude = float(a.mean() - b.mean()) if a.size and b.size else float("nan")
    if robust_magnitude is None:
        robust_magnitude = float(np.median(a) - np.median(b)) if a.size and b.size else float("nan")
    direction = "up" if magnitude > 0 else "down"
    if bad_direction is None:
        assessment = "shift"
    else:
        assessment = "deterioration" if direction == bad_direction else "improvement"
    persistent = a.size >= persistence
    big = abs(magnitude) >= materiality
    robust = np.isfinite(robust_magnitude) and abs(robust_magnitude) >= 0.5 * materiality and \
        np.sign(robust_magnitude) == np.sign(magnitude)
    # reverted: the latest observations are back near the old level
    tail = a[-min(persistence, a.size):] if a.size else a
    reverted = bool(check_reversion and a.size >= persistence and b.size and
                    abs(float(np.mean(tail)) - float(b.mean())) < 0.5 * materiality)
    reasons = []
    if not persistent:
        label = PENDING
        reasons.append(f"only {a.size} observation(s) since the change; {persistence} needed")
    else:
        if not big:
            reasons.append(f"|change| {abs(magnitude):.3g} below materiality {materiality:g}")
        if big and not robust:
            reasons.append("the shift is in the means but not the medians (outlier-driven)")
        if reverted:
            reasons.append("the latest observations are back near the old level")
        label = MEANINGFUL if (big and robust and not reverted) else ANOMALY
    return Classification(label=label, direction=direction, assessment=assessment, magnitude=float(magnitude),
                          materiality=float(materiality), persistent=bool(persistent), robust=bool(robust),
                          reverted=reverted, reasons=reasons)


def alert_title(alert_key: str, cls: Classification, unit: str, before_level: float | None = None,
                after_level: float | None = None) -> str:
    base = ALERT_TEXT.get(alert_key, "Structural change")
    verb = {"deterioration": "deteriorated", "improvement": "improved", "shift": "shifted"}[cls.assessment]
    u = "pp" if unit == "%" else ("" if unit in ("correlation", "beta", "log", "log variance") else f" {unit}")
    mag = f"{cls.magnitude:+.2f}{u}" if unit in ("correlation", "beta", "log", "log variance") else f"{cls.magnitude:+.1f}{u}"
    lv = ""
    if before_level is not None and after_level is not None and np.isfinite(before_level) and np.isfinite(after_level):
        fmt = "{:.2f}" if unit in ("correlation", "beta", "log", "log variance") else "{:.1f}"
        lv = f" (from {fmt.format(before_level)} to {fmt.format(after_level)})"
    return f"{base}: {verb} {mag}{lv}"
