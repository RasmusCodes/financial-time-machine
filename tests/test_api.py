"""REST API and CSV upload path (no downloaded data needed)."""
import numpy as np
import pytest

from ftm.api import detect
from ftm.upload import monitor_csv, monitor_values


def test_detect_functions():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0, 1, 100), rng.normal(3, 1, 60)].tolist()
    r = detect(x, "bocpd", {"expected_regime": 80, "window": 5, "threshold": 0.5})
    assert any(98 <= a <= 108 for a in r["alarms"])
    assert detect(x, "pelt")["changepoints"]
    assert detect(x, "cusum", {"mean": 0, "sd": 1})["alarms"]
    with pytest.raises(ValueError):
        detect(x, "nope")


def test_monitor_values_and_csv():
    rng = np.random.default_rng(1)
    v = np.r_[rng.normal(30, 1, 20), rng.normal(36, 1, 12)]
    r = monitor_values(v, freq="quarterly", materiality=2.0)
    assert r["alerts"] and r["alerts"][0]["classification"]["label"] == "economically_meaningful"
    csv = "date,value,series\n" + "\n".join(f"{d.date()},{x:.3f},margin" for d, x in
                                            zip(__import__("pandas").date_range("2015-03-31", periods=32, freq="QE"), v))
    out = monitor_csv(csv, freq="quarterly")
    assert out["series"][0]["n"] == 32 and "note" in out["series"][0]


def test_rest_endpoints():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from ftm.api import create_app
    c = TestClient(create_app())
    assert c.get("/health").json()["status"] == "ok"
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(0, 1, 80), rng.normal(4, 1, 40)].tolist()
    r = c.post("/detect", json={"values": x, "detector": "bocpd", "params": {"expected_regime": 60}})
    assert r.status_code == 200 and r.json()["alarms"]
    assert c.post("/detect", json={"values": x, "detector": "bad"}).status_code == 400
    csv = "date,value\n" + "\n".join(f"2020-{(i % 12) + 1:02d}-28,{v}" for i, v in enumerate(x[:12]))
    up = c.post("/upload?freq=annual", files={"file": ("x.csv", csv, "text/csv")})
    assert up.status_code == 200 and up.json()["series"]
