"""eta_app.py -- SwiftParcel ETA REST service (Part A).

Run:  ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --port 8000
"""
import math
import os
import threading
import time
import uuid

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, conlist, model_validator
from starlette.middleware.base import BaseHTTPMiddleware


MODEL_PATH = os.environ.get("ETA_MODEL", "data/eta_v1.joblib")
_bundle = joblib.load(MODEL_PATH)
model = _bundle["model"]                       # the estimator; tests monkeypatch model.predict
FEATURE_COLUMNS = list(_bundle["feature_columns"])
MODEL_VERSION = str(_bundle["version"])

app = FastAPI(title="SwiftParcel ETA")



class Delivery(BaseModel):
    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)              # 0 or 1
    weight_kg: float = Field(gt=0, le=1000)

    @model_validator(mode="after")
    def _feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 and n_stops > 20")
        return self


class PredictRequest(BaseModel):
    instances: conlist(Delivery, min_length=1, max_length=500)


# --------------------------------------------------------------------------- metrics (hand-rolled Prometheus text)
BUCKETS = [0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
_lock = threading.Lock()
_counts = {}                                   # (path, status) -> int
_hist = [0] * (len(BUCKETS) + 1)               # non-cumulative; last slot is +Inf
_sum = 0.0
_n = 0


def _observe(path, status, seconds):
    global _sum, _n
    with _lock:
        _counts[(path, str(status))] = _counts.get((path, str(status)), 0) + 1
        i = next((k for k, b in enumerate(BUCKETS) if seconds <= b), len(BUCKETS))
        _hist[i] += 1
        _sum += seconds
        _n += 1


def render_metrics():
    with _lock:
        lines = ["# HELP eta_requests_total Requests by path and status.",
                 "# TYPE eta_requests_total counter"]
        for (p, s), c in sorted(_counts.items()):
            lines.append(f'eta_requests_total{{path="{p}",status="{s}"}} {c}')
        lines += ["# HELP eta_request_latency_seconds Request latency.",
                  "# TYPE eta_request_latency_seconds histogram"]
        cum = 0
        for b, c in zip(BUCKETS, _hist):
            cum += c
            lines.append(f'eta_request_latency_seconds_bucket{{le="{b}"}} {cum}')
        cum += _hist[-1]
        lines.append(f'eta_request_latency_seconds_bucket{{le="+Inf"}} {cum}')
        lines.append(f"eta_request_latency_seconds_sum {_sum}")
        lines.append(f"eta_request_latency_seconds_count {_n}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- middleware: request id + metrics
class RequestContext(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = rid
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:                      # last-resort safety net: never leak internals
            response = JSONResponse({"error": "internal_error", "request_id": rid}, status_code=500)
        response.headers["X-Request-ID"] = rid
        route = request.scope.get("route")
        path = getattr(route, "path", None) or "unmatched"   # template, not raw URL -> bounded cardinality
        if request.url.path != "/metrics":
            _observe(path, response.status_code, time.perf_counter() - t0)
        return response


app.add_middleware(RequestContext)


@app.exception_handler(RequestValidationError)
async def _validation_handler(request: Request, exc: RequestValidationError):
    details = []
    for e in exc.errors():
        loc = [str(x) for x in e["loc"] if x != "body"]
        msg = str(e["msg"])
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        details.append({"field": ".".join(loc), "msg": msg})
    return JSONResponse({"error": "validation_failed", "details": details,
                         "request_id": request.state.request_id}, status_code=422)



@app.post("/v1/models/eta:predict")
def predict(req: PredictRequest, request: Request):
    rid = request.state.request_id
    try:
        X = pd.DataFrame([d.model_dump() for d in req.instances])[FEATURE_COLUMNS]
        preds = model.predict(X)
        out = [round(float(p), 1) for p in preds]
        if not all(math.isfinite(p) for p in out):
            raise ValueError("non-finite prediction")
    except Exception:
        return JSONResponse({"error": "internal_error", "request_id": rid}, status_code=500)
    return {"predictions": out, "model_version": MODEL_VERSION, "request_id": rid}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(render_metrics(), media_type="text/plain; version=0.0.4")
