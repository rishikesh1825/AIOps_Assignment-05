"""eta_ray.py -- Ray Serve application with a sticky canary (Module 4, Part C1).

    from eta_ray import build
    serve.run(build(weight=0.2), name="eta", route_prefix="/")
or from the CLI (assignment root folder):
    serve run partC.eta_ray:app            # weight 0.1, no extra work

Route: POST /v1/models/eta:predict   body {"customer_id": "...", "instances": [{7 features}, ...]}
       header X-Beta: 1 forces the candidate arm.
Response: {"predictions": [...], "model_version": "v1"|"v2", "served_by": replica id, "arm": "v1"|"v2"}

CPU budget (must fit on a 2-CPU Ray): router 1 x 0.25 + prod 2 x 0.25 + candidate max 3 x 0.25
= 1.5 CPU reserved at peak, leaving 0.5 CPU for the Serve controller/proxy and the driver.
Ideas (deployment + ingress router, handles, autoscaling_config) follow the Module 4 lecture
notebook on Ray Serve; the stable-hash sticky bucketing and code are my own.
"""
import hashlib
import os
import time
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Header
from pydantic import BaseModel, Field
from ray import serve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1_PATH = os.path.abspath(os.environ.get("ETA_V1", os.path.join(ROOT, "data", "eta_v1.joblib")))
V2_PATH = os.path.abspath(os.environ.get("ETA_V2", os.path.join(ROOT, "data", "eta_v2.joblib")))

REPLICA_CPU = 0.25
CANDIDATE_AUTOSCALING = {
    "min_replicas": 1,
    "initial_replicas": 1,
    "max_replicas": 3,
    "target_ongoing_requests": 2,     # scale out when a replica has > ~2 requests in flight
    "upscale_delay_s": 5,             # react to a sustained burst within seconds
    "downscale_delay_s": 60,          # but don't flap: wait a minute before removing replicas
}


# --------------------------------------------------------------------------- stable bucketing
def bucket(customer_id: str) -> float:
    """Deterministic value in [0, 1) from a customer id.
    SHA-256 is stable across processes, machines and restarts (unlike built-in hash(),
    which is salted per process by PYTHONHASHSEED)."""
    h = hashlib.sha256(customer_id.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def choose_arm(customer_id: str, weight: float, beta: bool = False) -> str:
    """Candidate iff bucket < weight. Raising weight only ADDS customers to the candidate."""
    return "v2" if beta or bucket(customer_id) < weight else "v1"


# --------------------------------------------------------------------------- request schema
class Delivery(BaseModel):
    distance_km: float = Field(..., ge=0.1, le=500)
    n_stops: int = Field(..., ge=1, le=60)
    hour: int = Field(..., ge=0, le=23)
    weekday: int = Field(..., ge=0, le=6)
    traffic_index: float = Field(..., ge=0, le=1)
    rain: int = Field(..., ge=0, le=1)
    weight_kg: float = Field(..., gt=0, le=1000)


class RoutedRequest(BaseModel):
    customer_id: str = Field(..., min_length=1)
    instances: List[Delivery] = Field(..., min_length=1, max_length=500)


# --------------------------------------------------------------------------- model deployment
@serve.deployment(ray_actor_options={"num_cpus": REPLICA_CPU}, max_ongoing_requests=8)
class EtaModel:
    def __init__(self, model_path: str, extra_work_ms: float = 0.0):
        bundle = joblib.load(model_path)                 # loaded ONCE per replica
        self.model = bundle["model"]
        self.features = list(bundle["feature_columns"])
        self.version = str(bundle["version"])
        self.extra_work_ms = float(extra_work_ms)
        try:
            self.replica_id = serve.get_replica_context().replica_id.unique_id
        except Exception:
            self.replica_id = f"pid-{os.getpid()}"

    def predict(self, rows: list) -> dict:
        if self.extra_work_ms > 0:                       # simulate a heavier model (CPU busy-wait)
            end = time.perf_counter() + self.extra_work_ms / 1000
            while time.perf_counter() < end:
                pass
        X = pd.DataFrame(rows)[self.features]
        preds = [round(float(p), 1) for p in self.model.predict(X)]
        return {"predictions": preds, "model_version": self.version, "served_by": self.replica_id}


# --------------------------------------------------------------------------- router (ingress)
api = FastAPI(title="SwiftParcel ETA canary router")


@serve.deployment(ray_actor_options={"num_cpus": REPLICA_CPU}, num_replicas=1)
@serve.ingress(api)
class Router:
    def __init__(self, prod_handle, cand_handle):
        self.prod = prod_handle
        self.cand = cand_handle
        self.weight = 0.1

    def reconfigure(self, config: dict):                 # user_config -> weight can change in place
        self.weight = float(config.get("weight", 0.1))

    @api.post("/v1/models/eta:predict")
    async def predict(self, req: RoutedRequest, x_beta: Optional[str] = Header(default=None)):
        arm = choose_arm(req.customer_id, self.weight, beta=(x_beta == "1"))
        handle = self.cand if arm == "v2" else self.prod
        out = await handle.predict.remote([d.model_dump() for d in req.instances])
        out["arm"] = arm
        return out

    @api.get("/healthz")
    def healthz(self):
        return {"status": "ok", "weight": self.weight}


def build(weight: float = 0.1, extra_work_ms: float = 0.0):
    """Return the Serve application (bound graph). weight = share of CUSTOMERS sent to v2."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    prod = EtaModel.options(name="EtaModel_prod_v1", num_replicas=2).bind(V1_PATH, extra_work_ms)
    cand = EtaModel.options(name="EtaModel_candidate_v2",
                            autoscaling_config=CANDIDATE_AUTOSCALING).bind(V2_PATH, extra_work_ms)
    return Router.options(user_config={"weight": weight}).bind(prod, cand)


app = build()   # for `serve run partC.eta_ray:app`
