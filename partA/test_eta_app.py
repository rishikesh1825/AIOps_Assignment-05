"""test_eta_app.py -- pytest suite for eta_app.py (Module 4, Part A2).

Run from the assignment root folder:
    pytest -v partA/test_eta_app.py
"""
import re
import uuid

import pytest
from fastapi.testclient import TestClient

import eta_app

client = TestClient(eta_app.app)
URL = "/v1/models/eta:predict"

GOOD = {"distance_km": 12.5, "n_stops": 4, "hour": 14, "weekday": 2,
        "traffic_index": 0.3, "rain": 0, "weight_kg": 5.0}


def row(**overrides):
    r = dict(GOOD)
    r.update(overrides)
    return r


def fields(resp):
    return [d["field"] for d in resp.json()["details"]]


# ------------------------------------------------------------------ happy path
def test_valid_single_request():
    r = client.post(URL, json={"instances": [GOOD]})
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"predictions", "model_version", "request_id"}
    assert len(body["predictions"]) == 1
    p = body["predictions"][0]
    assert isinstance(p, float) and p == round(p, 1)            # one decimal
    assert body["model_version"] == eta_app.MODEL_VERSION


def test_batch_order_preserved():
    # distances strongly increase -> ETAs must match single-row predictions in the same order
    rows = [row(distance_km=d) for d in (150.0, 1.0, 80.0, 20.0, 5.0)]
    batch = client.post(URL, json={"instances": rows}).json()["predictions"]
    singles = [client.post(URL, json={"instances": [x]}).json()["predictions"][0] for x in rows]
    assert batch == singles
    assert batch[0] > batch[2] > batch[3] > batch[1]


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": eta_app.MODEL_VERSION}


# ------------------------------------------------------------------ invalid input (different kinds)
def test_out_of_range_value_rejected():
    r = client.post(URL, json={"instances": [row(hour=24)]})
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_failed"
    assert any("hour" in f for f in fields(r))
    assert all({"field", "msg"} <= set(d) for d in body["details"])


def test_missing_field_rejected():
    bad = dict(GOOD)
    del bad["weight_kg"]
    r = client.post(URL, json={"instances": [bad]})
    assert r.status_code == 422
    assert any("weight_kg" in f for f in fields(r))


def test_wrong_type_rejected():
    r = client.post(URL, json={"instances": [row(n_stops="many")]})
    assert r.status_code == 422
    assert any("n_stops" in f for f in fields(r))


@pytest.mark.parametrize("field,value", [("rain", 2), ("weight_kg", 0), ("weight_kg", 1000.5),
                                         ("traffic_index", 1.2), ("distance_km", 0.05)])
def test_boundary_values_rejected(field, value):
    r = client.post(URL, json={"instances": [row(**{field: value})]})
    assert r.status_code == 422


def test_boundary_values_accepted():
    r = client.post(URL, json={"instances": [row(weight_kg=1000, traffic_index=1.0, rain=1,
                                                 hour=23, weekday=6, distance_km=0.1, n_stops=60)]})
    assert r.status_code == 200


def test_malformed_body_rejected():
    r = client.post(URL, json={"rows": [GOOD]})
    assert r.status_code == 422
    assert r.json()["error"] == "validation_failed"


# ------------------------------------------------------------------ cross-field rule
def test_cross_field_infeasible():
    r = client.post(URL, json={"instances": [GOOD, row(distance_km=151, n_stops=21)]})
    assert r.status_code == 422
    assert "infeasible" in r.text
    assert r.json()["error"] == "validation_failed"


def test_cross_field_edge_is_feasible():
    # exactly 150 km / 20 stops is allowed (rule uses strict >)
    r = client.post(URL, json={"instances": [row(distance_km=150, n_stops=20)]})
    assert r.status_code == 200


# ------------------------------------------------------------------ batch-size limits
def test_empty_batch_rejected():
    r = client.post(URL, json={"instances": []})
    assert r.status_code == 422


def test_batch_of_500_accepted_501_rejected():
    ok = client.post(URL, json={"instances": [GOOD] * 500})
    assert ok.status_code == 200 and len(ok.json()["predictions"]) == 500
    too_big = client.post(URL, json={"instances": [GOOD] * 501})
    assert too_big.status_code == 422


# ------------------------------------------------------------------ request id
def test_request_id_echoed():
    rid = "test-" + uuid.uuid4().hex
    r = client.post(URL, json={"instances": [GOOD]}, headers={"X-Request-ID": rid})
    assert r.headers["X-Request-ID"] == rid
    assert r.json()["request_id"] == rid


def test_request_id_generated_when_absent():
    r = client.post(URL, json={"instances": [GOOD]})
    rid = r.headers["X-Request-ID"]
    uuid.UUID(rid)                                   # raises if not a valid UUID
    assert r.json()["request_id"] == rid


def test_request_id_on_error_response():
    rid = "err-" + uuid.uuid4().hex
    r = client.post(URL, json={"instances": [row(hour=99)]}, headers={"X-Request-ID": rid})
    assert r.status_code == 422
    assert r.headers["X-Request-ID"] == rid and r.json()["request_id"] == rid
    r2 = client.post(URL, json={"instances": []})    # error without client id -> generated
    assert r2.json()["request_id"] == r2.headers["X-Request-ID"]
    uuid.UUID(r2.headers["X-Request-ID"])


# ------------------------------------------------------------------ metrics
def _counter(text, path, status):
    m = re.search(rf'eta_requests_total\{{path="{re.escape(path)}",status="{status}"\}} (\d+)', text)
    return int(m.group(1)) if m else 0


def test_metrics_output():
    before = client.get("/metrics").text
    client.post(URL, json={"instances": [GOOD]})
    client.post(URL, json={"instances": [row(hour=-1)]})
    text = client.get("/metrics").text
    assert _counter(text, URL, 200) == _counter(before, URL, 200) + 1
    assert _counter(text, URL, 422) == _counter(before, URL, 422) + 1
    assert re.search(r'eta_request_latency_seconds_bucket\{le="\+Inf"\} \d+', text)
    assert len(re.findall(r"eta_request_latency_seconds_bucket\{le=", text)) >= 5
    assert "eta_request_latency_seconds_sum" in text
    assert "eta_request_latency_seconds_count" in text


def test_metrics_endpoint_not_counted():
    for _ in range(3):
        client.get("/metrics")
    assert 'path="/metrics"' not in client.get("/metrics").text


# ------------------------------------------------------------------ generic 500
def test_inference_error_returns_generic_500(monkeypatch):
    class Boom:
        def predict(self, X):
            raise RuntimeError("secret internal detail: /opt/models/xyz")

    monkeypatch.setattr(eta_app, "model", Boom())
    rid = "boom-1"
    r = client.post(URL, json={"instances": [GOOD]}, headers={"X-Request-ID": rid})
    assert r.status_code == 500
    assert "secret" not in r.text and "Traceback" not in r.text and "RuntimeError" not in r.text
    assert r.json() == {"error": "internal_error", "request_id": rid}
    assert r.headers["X-Request-ID"] == rid
