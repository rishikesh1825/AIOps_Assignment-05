"""eta_mlflow.py -- MLflow registry, promotion gate (Module 4, Part B1 + B2).

Run from the assignment root folder (so that data/ and eta_data.py are found):
    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
    python partB/eta_mlflow.py register                      # B1: log + register v1, v2, set aliases
    python partB/eta_mlflow.py gate                          # B2: gate with default thresholds
    python partB/eta_mlflow.py gate --min-rel-gain 0.60      # B2: gate with a stricter MAE gain

Public functions (interface contract): register(), decide(prod, cand, **thresholds),
promotion_gate(**thresholds). Tracking URI comes from MLFLOW_TRACKING_URI
(default sqlite:///mlflow.db). The pyfunc-wrapper and alias ideas follow the Module 4
lecture notebook on MLflow; the code is my own.
"""
import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.pyfunc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:                      # so `import eta_data` works when run as a script
    sys.path.insert(0, ROOT)

MODEL_NAME = "eta-model"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]


# --------------------------------------------------------------------------- B1: custom pyfunc
class EtaPyfunc(mlflow.pyfunc.PythonModel):
    """Wraps a joblib bundle {model, feature_columns, version}.
    Output: DataFrame with columns eta_minutes (1 decimal) and model_version."""

    def load_context(self, context):
        bundle = joblib.load(context.artifacts["bundle"])
        self.model = bundle["model"]
        self.features = list(bundle["feature_columns"])
        self.version = str(bundle["version"])

    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[self.features]
        eta = np.round(self.model.predict(X).astype(float), 1)
        return pd.DataFrame({"eta_minutes": eta, "model_version": [self.version] * len(X)})


def _pinned_requirements():
    import sklearn
    return [f"mlflow=={mlflow.__version__}", f"scikit-learn=={sklearn.__version__}",
            f"pandas=={pd.__version__}", f"numpy=={np.__version__}", f"joblib=={joblib.__version__}"]


def register(data_dir=os.path.join(ROOT, "data")):
    """Log v1 (Ridge) and v2 (GBR) as pyfunc models, register them as eta-model,
    set aliases prod -> v1 and candidate -> v2. Returns {"prod": ver, "candidate": ver}."""
    import eta_data
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("eta-assignment")
    client = MlflowClient()
    fresh = eta_data.make_data(2000, seed=99)
    example = fresh[FEATURES].head(3)

    reg_versions = {}
    for v in ("v1", "v2"):
        path = os.path.join(data_dir, f"eta_{v}.joblib")
        wrapper = EtaPyfunc()
        # build the output example by running the wrapper locally -> exact output schema
        bundle = joblib.load(path)
        wrapper.model, wrapper.features, wrapper.version = bundle["model"], bundle["feature_columns"], v
        out_example = wrapper.predict(None, example)
        signature = infer_signature(example, out_example)
        mae = float(np.mean(np.abs(wrapper.predict(None, fresh[FEATURES])["eta_minutes"] - fresh.eta_minutes)))

        with mlflow.start_run(run_name=f"eta-{v}"):
            mlflow.log_params({"bundle_version": v, "estimator": type(bundle["model"]).__name__})
            mlflow.log_metric("fresh_mae", mae)
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=EtaPyfunc(),
                artifacts={"bundle": path},
                code_paths=[os.path.abspath(__file__)],     # so the class can be imported when served
                signature=signature,
                input_example=example,
                pip_requirements=_pinned_requirements(),
                registered_model_name=MODEL_NAME,
            )
        reg_versions[v] = str(info.registered_model_version)
        client.set_model_version_tag(MODEL_NAME, reg_versions[v], "bundle_version", v)
        print(f"logged {v}: registered {MODEL_NAME} version {reg_versions[v]}  (fresh MAE {mae:.2f})")

    client.set_registered_model_alias(MODEL_NAME, "prod", reg_versions["v1"])
    client.set_registered_model_alias(MODEL_NAME, "candidate", reg_versions["v2"])
    print_registry()
    return {"prod": reg_versions["v1"], "candidate": reg_versions["v2"]}


def print_registry():
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    alias_of = {}
    for alias, ver in client.get_registered_model(MODEL_NAME).aliases.items():
        alias_of.setdefault(str(ver), []).append(alias)
    print(f"\nRegistry table for '{MODEL_NAME}'  (tracking URI: {TRACKING_URI})\n")
    print("| version | alias | bundle | run_id |")
    print("|---|---|---|---|")
    for mv in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda m: int(m.version)):
        print(f"| {mv.version} | {', '.join(alias_of.get(str(mv.version), [])) or '-'} | "
              f"{mv.tags.get('bundle_version', '?')} | {mv.run_id} |")


# --------------------------------------------------------------------------- B2: pure decision
_EPS = 1e-9   # tolerance so that values exactly on a threshold count as "inside"


def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """Pure function. prod / cand: dicts with keys mae, mae_rush, mae_rain, p95_ms.

    Promote only if ALL hold:
      mae_gain   : (prod.mae - cand.mae) / prod.mae >= min_rel_gain
      latency    : cand.p95_ms <= max_p95_ms
      rush_slice : cand.mae_rush <= prod.mae_rush * (1 + max_slice_regression)
      rain_slice : cand.mae_rain <= prod.mae_rain * (1 + max_slice_regression)
    Slice regression is relative (0.05 = at most 5 % worse than prod on that slice).
    Returns {"criteria": {name: bool}, "promote": bool, "details": {name: {...numbers}}}.
    """
    rel_gain = (prod["mae"] - cand["mae"]) / prod["mae"]
    rush_reg = (cand["mae_rush"] - prod["mae_rush"]) / prod["mae_rush"]
    rain_reg = (cand["mae_rain"] - prod["mae_rain"]) / prod["mae_rain"]

    criteria = {
        "mae_gain": rel_gain >= min_rel_gain - _EPS,
        "latency": cand["p95_ms"] <= max_p95_ms + _EPS,
        "rush_slice": rush_reg <= max_slice_regression + _EPS,
        "rain_slice": rain_reg <= max_slice_regression + _EPS,
    }
    details = {
        "mae_gain": {"rel_gain": round(rel_gain, 4), "min_rel_gain": min_rel_gain,
                     "prod_mae": prod["mae"], "cand_mae": cand["mae"]},
        "latency": {"cand_p95_ms": cand["p95_ms"], "max_p95_ms": max_p95_ms},
        "rush_slice": {"rel_change": round(rush_reg, 4), "max_slice_regression": max_slice_regression,
                       "prod": prod["mae_rush"], "cand": cand["mae_rush"]},
        "rain_slice": {"rel_change": round(rain_reg, 4), "max_slice_regression": max_slice_regression,
                       "prod": prod["mae_rain"], "cand": cand["mae_rain"]},
    }
    return {"criteria": criteria, "promote": all(criteria.values()), "details": details}


# --------------------------------------------------------------------------- B2: gate with real models
def _evaluate(model, fresh, n_latency=200):
    pred = model.predict(fresh[FEATURES])["eta_minutes"].to_numpy()
    err = np.abs(pred - fresh.eta_minutes.to_numpy())
    rush = fresh.hour.isin(RUSH_HOURS).to_numpy()
    rain = (fresh.rain == 1).to_numpy()
    rows = [fresh[FEATURES].iloc[[i]] for i in range(n_latency)]
    for r in rows[:10]:                                   # warm-up, not timed
        model.predict(r)
    lat = []
    for r in rows:
        t0 = time.perf_counter()
        model.predict(r)
        lat.append((time.perf_counter() - t0) * 1000)
    return {"mae": round(float(err.mean()), 4), "mae_rush": round(float(err[rush].mean()), 4),
            "mae_rain": round(float(err[rain].mean()), 4),
            "p95_ms": round(float(np.percentile(lat, 95)), 3)}


def promotion_gate(**thresholds):
    """Load eta-model@prod and eta-model@candidate, evaluate both on fresh data
    (make_data(2000, seed=99)), measure p95 over 200 single-row predictions, call decide()."""
    import eta_data
    mlflow.set_tracking_uri(TRACKING_URI)
    fresh = eta_data.make_data(2000, seed=99)
    metrics = {}
    for alias in ("prod", "candidate"):
        m = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{alias}")
        metrics[alias] = _evaluate(m, fresh)
    result = decide(metrics["prod"], metrics["candidate"], **thresholds)
    result["metrics"] = metrics
    result["thresholds"] = thresholds
    return result


# --------------------------------------------------------------------------- CLI
if __name__ == "__main__":
    import eta_mlflow as _self      # use the importable module so the pickled class is by reference
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    sub.add_parser("registry")
    g = sub.add_parser("gate")
    g.add_argument("--min-rel-gain", type=float)
    g.add_argument("--max-p95-ms", type=float)
    g.add_argument("--max-slice-regression", type=float)
    a = ap.parse_args()
    if a.cmd == "register":
        _self.register()
    elif a.cmd == "registry":
        _self.print_registry()
    else:
        th = {k: v for k, v in {"min_rel_gain": a.min_rel_gain, "max_p95_ms": a.max_p95_ms,
                                "max_slice_regression": a.max_slice_regression}.items() if v is not None}
        res = _self.promotion_gate(**th)
        print(f"promotion_gate({', '.join(f'{k}={v}' for k, v in th.items()) or 'defaults'})")
        print(json.dumps(res, indent=2))
        print("\nDECISION:", "PROMOTE candidate" if res["promote"] else "DO NOT PROMOTE (keep prod)")
