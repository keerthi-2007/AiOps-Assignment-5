"""eta_ray.py -- Ray Serve app with a *sticky* canary between prod (v1) and candidate (v2) (Part C).

    from eta_ray import build
    serve.run(build(weight=0.2), route_prefix="/")
    POST /v1/models/eta:predict  {"customer_id": "...", "instances": [{...7 features...}]}

CPU budget (all on 2 CPUs):  prod 2 x 0.25 + candidate <=3 x 0.25 (min 1) + router 1 x 0.25 = 1.0 min / 1.5 max.
"""
import hashlib
import os
import time
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Header
from pydantic import BaseModel, Field
from ray import serve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROD_PATH = os.environ.get("ETA_PROD_MODEL", "data/eta_v1.joblib")
CAND_PATH = os.environ.get("ETA_CAND_MODEL", "data/eta_v2.joblib")
CPU_PER_REPLICA = 0.25


def _resolve(path: str) -> str:
    """Absolute path of a bundle: as given (cwd), else relative to the repo root."""
    return os.path.abspath(path) if os.path.exists(path) else os.path.join(ROOT, path)


def bucket(customer_id: str) -> float:
    """Stable value in [0, 1) for a customer: first 8 bytes of SHA-256 -- identical in every process, on every
    machine, across restarts (unlike builtin hash(), which is salted per process)."""
    h = hashlib.sha256(customer_id.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def arm_for(customer_id: str, weight: float) -> str:
    """Candidate iff bucket < weight. Monotone in weight: raising it only ever ADDS customers to the candidate."""
    return "v2" if bucket(customer_id) < weight else "v1"


class Delivery(BaseModel):
    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000)


class PredictRequest(BaseModel):
    customer_id: str = Field(min_length=1)
    instances: list[Delivery] = Field(min_length=1, max_length=500)


@serve.deployment
class EtaModel:
    """Loads a bundle ONCE per replica; predicts a batch of rows."""

    def __init__(self, path: str, extra_work_ms: float = 0.0):
        b = joblib.load(path)
        self.model, self.cols, self.version = b["model"], list(b["feature_columns"]), str(b["version"])
        self.extra_work_s = extra_work_ms / 1000.0

    def predict(self, rows: list) -> dict:
        if self.extra_work_s:
            time.sleep(self.extra_work_s)           # simulates a heavier model (used to exercise autoscaling)
        X = pd.DataFrame(rows)[self.cols]
        return {"predictions": [round(float(p), 1) for p in self.model.predict(X)], "model_version": self.version}


api = FastAPI(title="SwiftParcel ETA canary")


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": CPU_PER_REPLICA})
@serve.ingress(api)
class Router:
    def __init__(self, prod, cand, weight: float):
        self.prod, self.cand, self.weight = prod, cand, float(weight)

    @api.post("/v1/models/eta:predict")
    async def predict(self, req: PredictRequest, x_beta: Optional[str] = Header(default=None)):
        arm = "v2" if (x_beta == "1" or arm_for(req.customer_id, self.weight) == "v2") else "v1"
        handle = self.cand if arm == "v2" else self.prod
        out = await handle.predict.remote([d.model_dump() for d in req.instances])
        return {**out, "arm": arm}

    @api.get("/healthz")
    async def healthz(self):
        return {"status": "ok", "weight": self.weight}


def build(weight: float = 0.1, extra_work_ms: float = 0.0):
    """Return the Serve application. prod: 2 fixed replicas; candidate: autoscaling 1..3 replicas."""
    prod = EtaModel.options(
        name="EtaProd", num_replicas=2, ray_actor_options={"num_cpus": CPU_PER_REPLICA},
    ).bind(_resolve(PROD_PATH), extra_work_ms)
    cand = EtaModel.options(
        name="EtaCandidate", ray_actor_options={"num_cpus": CPU_PER_REPLICA}, max_ongoing_requests=8,
        autoscaling_config=dict(min_replicas=1, max_replicas=3, initial_replicas=1,
                                target_ongoing_requests=2, upscale_delay_s=2, downscale_delay_s=30),
    ).bind(_resolve(CAND_PATH), extra_work_ms)
    return Router.bind(prod, cand, weight)
