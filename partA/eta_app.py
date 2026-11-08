"""eta_app.py -- SwiftParcel ETA REST service (Module 4, Part A1).

Run (from the assignment root folder, so that data/ is found):
    uvicorn eta_app:app --app-dir partA --port 8000
    ETA_MODEL=data/eta_v2.joblib uvicorn eta_app:app --app-dir partA --port 8000

Endpoints
    POST /v1/models/eta:predict   {"instances": [{7 features}, ...]} -> predictions
    GET  /healthz                 {"status": "ok", "model_version": ...}
    GET  /metrics                 Prometheus text format

Ideas (request-id middleware, hand-rolled Prometheus counter/histogram, model loaded once
at import) follow the Module 4 lecture notebook on the churn REST service; the code is my own.
"""
import os
import threading
import time
import uuid
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------- model (loaded ONCE)
MODEL_PATH = os.environ.get("ETA_MODEL", "data/eta_v1.joblib")
_bundle = joblib.load(MODEL_PATH)
model = _bundle["model"]                       # module-level estimator (has .predict)
FEATURE_COLUMNS: List[str] = list(_bundle["feature_columns"])
MODEL_VERSION: str = str(_bundle["version"])

MAX_BATCH = 500


# --------------------------------------------------------------------------- request schema
class Delivery(BaseModel):
    model_config = ConfigDict(extra="ignore")

    distance_km: float = Field(..., ge=0.1, le=500)
    n_stops: int = Field(..., ge=1, le=60)
    hour: int = Field(..., ge=0, le=23)
    weekday: int = Field(..., ge=0, le=6)
    traffic_index: float = Field(..., ge=0, le=1)
    rain: int = Field(..., ge=0, le=1)
    weight_kg: float = Field(..., gt=0, le=1000)

    @model_validator(mode="after")
    def _feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 together with n_stops > 20")
        return self


class PredictRequest(BaseModel):
    instances: List[Delivery] = Field(..., min_length=1, max_length=MAX_BATCH)


# --------------------------------------------------------------------------- metrics (thread-safe)
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
_lock = threading.Lock()
_req_count: dict = {}                       # (path, status) -> count
_bucket_counts = [0] * len(BUCKETS)         # cumulative is computed at render time
_lat_sum = 0.0
_lat_count = 0


def _observe(path: str, status: int, seconds: float) -> None:
    global _lat_sum, _lat_count
    with _lock:
        key = (path, str(status))
        _req_count[key] = _req_count.get(key, 0) + 1
        for i, b in enumerate(BUCKETS):
            if seconds <= b:
                _bucket_counts[i] += 1
                break
        _lat_sum += seconds
        _lat_count += 1


def _render_metrics() -> str:
    with _lock:
        lines = ["# HELP eta_requests_total Total HTTP requests by path and status.",
                 "# TYPE eta_requests_total counter"]
        for (path, status), n in sorted(_req_count.items()):
            lines.append(f'eta_requests_total{{path="{path}",status="{status}"}} {n}')
        lines += ["# HELP eta_request_latency_seconds Request latency in seconds.",
                  "# TYPE eta_request_latency_seconds histogram"]
        cum = 0
        for b, n in zip(BUCKETS, _bucket_counts):
            cum += n
            lines.append(f'eta_request_latency_seconds_bucket{{le="{b}"}} {cum}')
        lines.append(f'eta_request_latency_seconds_bucket{{le="+Inf"}} {_lat_count}')
        lines.append(f"eta_request_latency_seconds_sum {_lat_sum:.6f}")
        lines.append(f"eta_request_latency_seconds_count {_lat_count}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- app
app = FastAPI(title="SwiftParcel ETA service", version=MODEL_VERSION)


def _error_500(request_id: str) -> JSONResponse:
    return JSONResponse(status_code=500,
                        content={"error": "internal_error", "request_id": request_id},
                        headers={"X-Request-ID": request_id})


@app.middleware("http")
async def request_id_and_metrics(request: Request, call_next):
    rid = request.headers.get("x-request-id") or str(uuid.uuid4())
    request.state.request_id = rid
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:                     # anything that escaped a handler -> generic 500
        response = _error_500(rid)
    response.headers["X-Request-ID"] = rid
    path = request.url.path
    if path != "/metrics":                # /metrics is not counted
        route = request.scope.get("route")
        label = getattr(route, "path", None) or "unmatched"   # bounded label cardinality
        _observe(label, response.status_code, time.perf_counter() - t0)
    return response


def _rid(request: Request) -> str:
    return getattr(request.state, "request_id", None) or str(uuid.uuid4())


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    details = []
    for e in exc.errors():
        loc = [str(p) for p in e.get("loc", ()) if p != "body"]
        details.append({"field": ".".join(loc) or "body", "msg": e.get("msg", "invalid")})
    rid = _rid(request)
    return JSONResponse(status_code=422,
                        content={"error": "validation_failed", "details": details, "request_id": rid},
                        headers={"X-Request-ID": rid})


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    return _error_500(_rid(request))


@app.post("/v1/models/eta:predict")
def predict(req: PredictRequest, request: Request):
    rid = _rid(request)
    try:
        X = pd.DataFrame([d.model_dump() for d in req.instances])[FEATURE_COLUMNS]
        preds = [round(float(p), 1) for p in model.predict(X)]
    except Exception:
        return _error_500(rid)            # generic: no stack trace / internals in the body
    return {"predictions": preds, "model_version": MODEL_VERSION, "request_id": rid}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(_render_metrics(), media_type="text/plain; version=0.0.4")
