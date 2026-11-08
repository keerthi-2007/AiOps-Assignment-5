"""test_eta_app.py -- pytest suite for eta_app.py.
Run from the repo root (where data/ lives):  pytest partA -q
"""
import os
import re
import sys
import uuid

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ETA_MODEL", "data/eta_v1.joblib")
import eta_app  # noqa: E402

client = TestClient(eta_app.app, raise_server_exceptions=False)

GOOD = dict(distance_km=10.0, n_stops=3, hour=8, weekday=2, traffic_index=0.5, rain=0, weight_kg=5.0)


def row(**kw):
    return {**GOOD, **kw}


def post(instances, **kw):
    return client.post("/v1/models/eta:predict", json={"instances": instances}, **kw)


def test_valid_request():
    r = post([GOOD])
    assert r.status_code == 200
    j = r.json()
    assert len(j["predictions"]) == 1 and isinstance(j["predictions"][0], float)
    assert j["predictions"][0] == round(j["predictions"][0], 1)          # one decimal
    assert j["model_version"] == "v1"
    assert j["request_id"] == r.headers["X-Request-ID"]


def test_batch_order_preserved():
    rows = [row(distance_km=d) for d in (5, 50, 100, 20, 80)]
    batch = post(rows).json()["predictions"]
    singles = [post([x]).json()["predictions"][0] for x in rows]
    assert batch == singles
    assert batch != sorted(batch)                                        # order genuinely not monotone


@pytest.mark.parametrize("bad", [
    row(distance_km=0.05),          # below range
    row(distance_km=501),           # above range
    row(rain=2),                    # not 0/1
    row(weight_kg=0),               # must be > 0
    row(hour=24),
    row(traffic_index=1.5),
])
def test_out_of_range_rejected(bad):
    r = post([bad])
    assert r.status_code == 422
    j = r.json()
    assert j["error"] == "validation_failed"
    assert j["details"] and {"field", "msg"} <= set(j["details"][0])
    assert j["request_id"] == r.headers["X-Request-ID"]


def test_missing_field_rejected_and_names_field():
    bad = dict(GOOD)
    del bad["weight_kg"]
    r = post([bad])
    assert r.status_code == 422
    assert any("weight_kg" in d["field"] for d in r.json()["details"])


def test_wrong_type_rejected():
    r = post([row(n_stops="many")])
    assert r.status_code == 422
    assert any("n_stops" in d["field"] for d in r.json()["details"])


def test_cross_field_infeasible():
    r = post([row(distance_km=151, n_stops=21)])
    assert r.status_code == 422
    assert "infeasible" in r.text.lower()
    # each condition alone is fine; boundaries are not infeasible (strict >)
    assert post([row(distance_km=151, n_stops=20)]).status_code == 200
    assert post([row(distance_km=150, n_stops=21)]).status_code == 200
    assert post([row(distance_km=150, n_stops=20)]).status_code == 200


def test_batch_size_limits():
    assert post([]).status_code == 422                                   # 0 rows
    assert post([GOOD] * 500).status_code == 200                         # upper limit ok
    assert len(post([GOOD] * 500).json()["predictions"]) == 500
    assert post([GOOD] * 501).status_code == 422                         # one too many


def test_request_id_echoed():
    r = post([GOOD], headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"
    assert r.json()["request_id"] == "abc-123"


def test_request_id_generated_when_absent():
    r = post([GOOD])
    rid = r.headers["X-Request-ID"]
    uuid.UUID(rid)                                                       # valid UUID
    assert r.json()["request_id"] == rid
    assert post([GOOD]).headers["X-Request-ID"] != rid                   # unique per request


def test_request_id_in_error_response():
    r = post([row(rain=5)], headers={"X-Request-ID": "err-77"})
    assert r.status_code == 422
    assert r.headers["X-Request-ID"] == "err-77" and r.json()["request_id"] == "err-77"
    r2 = post([row(rain=5)])
    assert r2.headers["X-Request-ID"] == r2.json()["request_id"]


def test_malformed_json_is_422_with_request_id():
    r = client.post("/v1/models/eta:predict", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422 and r.json()["error"] == "validation_failed"
    assert "X-Request-ID" in r.headers


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_version": "v1"}
    assert "X-Request-ID" in r.headers


def _metric(text, name, **labels):
    pat = name + r"\{" + ",".join(f'{k}="{v}"' for k, v in labels.items()) + r"\} (\S+)"
    m = re.search(pat, text)
    return float(m.group(1)) if m else 0.0


def test_metrics_output_and_counting():
    path = '/v1/models/eta:predict'
    before = client.get("/metrics").text
    ok0 = _metric(before, "eta_requests_total", path=path, status="200")
    bad0 = _metric(before, "eta_requests_total", path=path, status="422")
    post([GOOD]); post([GOOD]); post([row(rain=9)])
    t = client.get("/metrics").text
    assert _metric(t, "eta_requests_total", path=path, status="200") == ok0 + 2
    assert _metric(t, "eta_requests_total", path=path, status="422") == bad0 + 1
    assert "# TYPE eta_request_latency_seconds histogram" in t
    assert len(re.findall(r"eta_request_latency_seconds_bucket\{le=", t)) >= 4
    assert 'le="+Inf"' in t
    assert "eta_request_latency_seconds_sum" in t and "eta_request_latency_seconds_count" in t
    # cumulative buckets are monotone and +Inf equals _count
    vals = [float(v) for v in re.findall(r"_bucket\{le=\"[^\"]+\"\} (\S+)", t)]
    assert vals == sorted(vals)
    assert vals[-1] == float(re.search(r"eta_request_latency_seconds_count (\S+)", t).group(1))


def test_metrics_endpoint_not_counted():
    client.get("/metrics")
    t1 = client.get("/metrics").text
    t2 = client.get("/metrics").text
    assert 'path="/metrics"' not in t2
    assert _metric(t1, "eta_request_latency_seconds_count") == _metric(t2, "eta_request_latency_seconds_count")


def test_inference_failure_is_generic_500(monkeypatch):
    def boom(X):
        raise RuntimeError("secret internal detail /srv/model.pkl")
    monkeypatch.setattr(eta_app.model, "predict", boom)
    r = post([GOOD], headers={"X-Request-ID": "r500"})
    assert r.status_code == 500
    assert "secret" not in r.text and "RuntimeError" not in r.text and "/srv" not in r.text
    assert r.headers["X-Request-ID"] == "r500"
    assert 'status="500"' in client.get("/metrics").text
