"""Monitor and alert logic on series with known changes."""
import numpy as np
import pandas as pd
import pytest

from ftm.alerts import ANOMALY, MEANINGFUL, PENDING, classify
from ftm.monitor import SeriesInput, compare_regimes, monitor_series


def _quarters(n, start="2010-03-31"):
    d = pd.date_range(start, periods=n, freq="QE")
    return d, d + pd.Timedelta(days=35)


def test_classify_labels():
    before = [40.0, 41.0, 40.5, 39.8, 40.2]
    assert classify(before, [36.0, 35.5], 2.0, 2, "down").label == MEANINGFUL
    assert classify(before, [36.0], 2.0, 2, "down").label == PENDING
    assert classify(before, [39.5, 39.9], 2.0, 2, "down").label == ANOMALY            # too small
    c = classify(before, [36.0, 35.8, 40.3, 40.1], 2.0, 2, "down")
    assert c.label == ANOMALY and c.reverted                                          # back near the old level
    out = classify(before, [40.0, 40.1, 25.0, 40.2], 2.0, 2, "down")                  # one extreme quarter
    assert out.label == ANOMALY and not out.robust
    assert classify(before, [36.0, 35.5], 2.0, 2, "down").assessment == "deterioration"
    assert classify(before, [44.0, 44.5], 2.0, 2, "down").assessment == "improvement"


def test_compare_regimes_interval_covers_truth():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(200):
        b, a = rng.normal(0, 1, 20), rng.normal(1.0, 1, 12)
        ci = compare_regimes(b, a)["ci"]
        hits += ci[0] <= 1.0 <= ci[1]
    assert 0.84 <= hits / 200 <= 0.96          # nominal 90%


def test_monitor_finds_margin_drop_point_in_time():
    rng = np.random.default_rng(1)
    vals = np.r_[rng.normal(45, 0.8, 24), rng.normal(39, 0.8, 16)]
    d, k = _quarters(40)
    s = SeriesInput("TEST", "gross_margin", d, vals, k, evidence=[{"accn": f"A{i}"} for i in range(40)])
    out = monitor_series(s, replay=True, lr_mc=200)
    alerts = [a for a in out["alerts"] if a["classification"]["label"] == MEANINGFUL]
    assert alerts, out["alerts"]
    a = alerts[0]
    assert abs(pd.Timestamp(a["change_date"]) - d[24]) <= pd.Timedelta(days=200)
    assert a["classification"]["assessment"] == "deterioration"
    # point in time: the alarm is known no earlier than the filing of the first post-change quarter
    assert pd.Timestamp(a["alarm_known_at"]) >= k[24]
    assert a["evidence"]["observations"][0]["filing"]["accn"].startswith("A")
    assert 24 in out["hindsight"]["fearnhead_map"] or 23 in out["hindsight"]["fearnhead_map"]
    assert len(out["replay"]) == 40 - 8


def test_out_of_order_publication_dates_are_respected():
    """A quarter first published after later quarters delays everything that follows it (running maximum)."""
    rng = np.random.default_rng(4)
    vals = np.r_[rng.normal(45, 0.8, 20), rng.normal(39, 0.8, 12)]
    d, k = _quarters(32)
    k = k.to_series().reset_index(drop=True)
    k.iloc[5] = pd.Timestamp("2013-06-30")          # quarter 5 (2011) first reported two years later
    out = monitor_series(SeriesInput("TEST", "gross_margin", d, vals, pd.DatetimeIndex(k)), replay=False, lr_mc=100)
    ka = pd.to_datetime(pd.Series(out["known_at"]))
    assert ka.is_monotonic_increasing
    assert ka.iloc[5] == pd.Timestamp("2013-06-30") and ka.iloc[6] >= pd.Timestamp("2013-06-30")
    assert out["observations"][6]["known_at"] == str(k.iloc[6].date())   # the value's own date is kept
    for a in out["alerts"]:
        if a["decision_known_at"]:
            assert a["decision_known_at"] >= a["alarm_known_at"]


def test_monitor_quiet_on_stable_series():
    rng = np.random.default_rng(2)
    vals = rng.normal(20, 1.0, 60)
    d, k = _quarters(60)
    out = monitor_series(SeriesInput("TEST", "operating_margin", d, vals, k), replay=False, lr_mc=100)
    assert sum(a["classification"]["label"] == MEANINGFUL for a in out["alerts"]) == 0


def test_monitor_pair_models():
    rng = np.random.default_rng(3)
    n = 400
    z = rng.standard_normal((n, 2))
    rho = np.where(np.arange(n) < 250, 0.1, 0.8)
    x2 = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    X = np.column_stack([z[:, 0], x2])
    d = pd.date_range("2015-01-02", periods=n, freq="W-FRI")
    out = monitor_series(SeriesInput("TEST", "corr_benchmark", d, X, d, publish_values=False), replay=False)
    big = [a for a in out["alerts"] if a["classification"]["label"] == MEANINGFUL]
    assert big and any(240 <= d.get_loc(pd.Timestamp(a["change_date"])) <= 275 for a in big)
    assert "observations" in out and "value" not in out["observations"][0]
