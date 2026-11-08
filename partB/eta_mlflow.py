"""eta_mlflow.py -- MLflow registry, multi-criteria promotion gate (Part B).

Usage (from the repo root, after `python eta_data.py`):
    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db        # default if unset
    python partB/eta_mlflow.py register
    python partB/eta_mlflow.py gate [--min-rel-gain 0.6]
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.getcwd(), os.path.dirname(HERE)):      # make eta_data importable from the repo root
    if p not in sys.path:
        sys.path.append(p)

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.models.signature import ModelSignature
from mlflow.types import ColSpec, Schema

MODEL_NAME = "eta-model"
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]
EPS = 1e-12


def _tracking_uri():
    uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(uri)
    return uri


class EtaPyfunc(mlflow.pyfunc.PythonModel):
    """Wraps a {model, feature_columns, version} joblib bundle."""

    def load_context(self, context):
        b = joblib.load(context.artifacts["bundle"])
        self.model, self.cols, self.version = b["model"], list(b["feature_columns"]), str(b["version"])

    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[self.cols]
        pred = np.round(self.model.predict(X), 1)
        return pd.DataFrame({"eta_minutes": pred.astype(float), "model_version": self.version})


def _signature():
    inp = Schema([ColSpec("double", c) for c in FEATURES])      # double accepts int JSON values too
    out = Schema([ColSpec("double", "eta_minutes"), ColSpec("string", "model_version")])
    return ModelSignature(inputs=inp, outputs=out)


def _pip_requirements():
    import sklearn
    return [f"mlflow=={mlflow.__version__}", f"scikit-learn=={sklearn.__version__}", f"pandas=={pd.__version__}",
            f"numpy=={np.__version__}", f"joblib=={joblib.__version__}"]


def register(data_dir="data"):
    """Log both bundles as pyfunc models, register as eta-model, alias prod->v1, candidate->v2.
    Returns {"v1": <registry version>, "v2": <registry version>}."""
    _tracking_uri()
    mlflow.set_experiment("eta")
    example = pd.read_csv(f"{data_dir}/eta_fresh.csv")[FEATURES].head(5).astype(float)
    client = mlflow.MlflowClient()
    versions = {}
    for v in ("v1", "v2"):
        with mlflow.start_run(run_name=f"eta-{v}"):
            info = mlflow.pyfunc.log_model(
                name="model", python_model=EtaPyfunc(),
                artifacts={"bundle": f"{data_dir}/eta_{v}.joblib"},
                signature=_signature(), input_example=example,
                pip_requirements=_pip_requirements(), code_paths=[os.path.abspath(__file__)],
                registered_model_name=MODEL_NAME)
            versions[v] = info.registered_model_version
    client.set_registered_model_alias(MODEL_NAME, "prod", versions["v1"])
    client.set_registered_model_alias(MODEL_NAME, "candidate", versions["v2"])
    return versions


def registry_table():
    _tracking_uri()
    c = mlflow.MlflowClient()
    rows = []
    for mv in sorted(c.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda m: int(m.version)):
        run = c.get_run(mv.run_id)
        aliases = c.get_model_version(MODEL_NAME, mv.version).aliases     # search results omit aliases
        rows.append({"version": mv.version, "alias": ",".join(sorted(aliases)) or "-",
                     "bundle": run.info.run_name})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- the gate
def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """Pure function. prod/cand: dicts with mae, mae_rush, mae_rain, p95_ms.
    Slice regression is RELATIVE: cand_slice_mae <= prod_slice_mae * (1 + max_slice_regression)."""
    gain = (prod["mae"] - cand["mae"]) / prod["mae"] if prod["mae"] > 0 else 0.0
    criteria = {
        "mae_gain": bool(gain >= min_rel_gain - EPS),
        "p95_latency": bool(cand["p95_ms"] <= max_p95_ms + EPS),
        "rush_slice": bool(cand["mae_rush"] <= prod["mae_rush"] * (1 + max_slice_regression) + EPS),
        "rain_slice": bool(cand["mae_rain"] <= prod["mae_rain"] * (1 + max_slice_regression) + EPS),
    }
    return {"criteria": criteria, "promote": all(criteria.values())}


def _evaluate(model, df, n_latency=200):
    pred = model.predict(df[FEATURES].astype(float))["eta_minutes"].to_numpy()
    err = np.abs(pred - df["eta_minutes"].to_numpy())
    rush = df["hour"].isin(RUSH_HOURS).to_numpy()
    rain = (df["rain"] == 1).to_numpy()
    rows = df[FEATURES].astype(float).head(n_latency)
    for i in range(10):                                           # warm-up
        model.predict(rows.iloc[[i]])
    lat = []
    for i in range(n_latency):
        t0 = time.perf_counter()
        model.predict(rows.iloc[[i]])
        lat.append((time.perf_counter() - t0) * 1000)
    return {"mae": float(err.mean()), "mae_rush": float(err[rush].mean()), "mae_rain": float(err[rain].mean()),
            "p95_ms": float(np.percentile(lat, 95))}


def promotion_gate(**thresholds):
    """Load @prod and @candidate, evaluate on fresh data, decide."""
    import eta_data
    _tracking_uri()
    prod = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@prod")
    cand = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@candidate")
    fresh = eta_data.make_data(2000, seed=99)
    mp, mc = _evaluate(prod, fresh), _evaluate(cand, fresh)
    out = decide(mp, mc, **thresholds)
    out["metrics"] = {"prod": mp, "candidate": mc}
    out["thresholds"] = thresholds or "defaults"
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "gate"])
    ap.add_argument("--min-rel-gain", type=float)
    ap.add_argument("--max-p95-ms", type=float)
    ap.add_argument("--max-slice-regression", type=float)
    a = ap.parse_args()
    if a.cmd == "register":
        print("registered:", register())
        print(registry_table().to_string(index=False))
    else:
        th = {k: v for k, v in dict(min_rel_gain=a.min_rel_gain, max_p95_ms=a.max_p95_ms,
                                    max_slice_regression=a.max_slice_regression).items() if v is not None}
        print(json.dumps(promotion_gate(**th), indent=2))
