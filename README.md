# SwiftParcel ETA Model Serving — AIOps Module 4

**Assignment 5 · Roll number: DA24B051 · Python 3.10+ · CPU only**

This project takes two trained delivery-time prediction models and serves them in four connected stages: a FastAPI REST service, MLflow model registration and promotion checks, a sticky Ray Serve canary, and a release smoke test. The target is delivery time in minutes, predicted from seven inputs: `distance_km`, `n_stops`, `hour`, `weekday`, `traffic_index`, `rain` and `weight_kg`.

The two supplied models are:

- **v1:** Ridge regression (the initial production model).
- **v2:** Gradient Boosting Regressor (the candidate model).

See `REPORT.md` for the measurements, decisions and discussion of results.

## 1. Files and folders

| File/folder | Purpose |
|---|---|
| `eta_data.py` | Starter script that generates the datasets and both trained model bundles. |
| `load_test.py` | Provided load generator for performance tests. |
| `requirements.txt` | Python dependencies. |
| `partA/eta_app.py` | FastAPI prediction endpoint, validation, request IDs, health check and Prometheus metrics. |
| `partA/test_eta_app.py` | Unit tests for the REST service. |
| `partA/loadtest_*.json` | Saved load-test measurements for one worker, two workers and batches. |
| `partB/eta_mlflow.py` | MLflow registration, aliases and promotion-gate logic. |
| `partB/test_gate.py` | Unit tests for promotion decisions, including boundaries. |
| `partB/shadow.py` | Sends identical requests to the two MLflow servers and compares responses. |
| `partB/gate_output.txt`, `shadow_output.txt`, `registry_table.txt` | Saved MLflow results. |
| `partC/eta_ray.py` | Ray Serve deployments and stable customer-level canary routing. |
| `partC/verify_ray.py`, `verify_output.txt` | Canary verification script and saved output. |
| `partD/smoke_eta.py` | Release smoke test; exits 0 on success and 1 on failure. |
| `partD/smoke_output.txt`, `smoke_v2_output.txt` | Saved v1 and v2 smoke-test results when available. |
| `report-2.pdf` | Assignment report and interpretation of the measurements. |
| `AI_DISCLOSURE.md` |  About usage of LLM's. |


The `data/` folder, joblib model bundles, MLflow SQLite database and MLflow artefacts are **generated locally** and are not included in the assignment submission ZIP.
## 2. Set up the project

Run these commands from the project root (the folder containing `eta_data.py`). The assignment starter files should be alongside the `partA`–`partD` folders.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python eta_data.py
```

Generate a small request sample for the load generator:

```bash
python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"
```

Python 3.11.18 was used for the reported VM runs. Python 3.10+ is allowed by the assignment. The experiments were reproduced on an ARM64 Ubuntu QEMU VM with four virtual CPUs and 7.2 GiB RAM.

## 3. Part A — FastAPI service

Run the tests first:

```bash
pytest partA -q
```

Start the v1 service in **Terminal 1**:

```bash
ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --app-dir partA --host 127.0.0.1 --port 8001
```

In **Terminal 2**, check the service:

```bash
curl http://127.0.0.1:8001/healthz
curl http://127.0.0.1:8001/metrics
```

Send a prediction request:

```bash
curl -X POST http://127.0.0.1:8001/v1/models/eta:predict \
  -H 'Content-Type: application/json' \
  -d '{"instances":[{"distance_km":20,"n_stops":5,"hour":11,"weekday":2,"traffic_index":0.4,"rain":0,"weight_kg":8}]}'
```

The response includes `predictions`, `model_version` and `request_id`. Invalid inputs return HTTP 422. The `/metrics` endpoint exposes request counts and latency histogram measurements.

Run the concurrency load test while v1 is running:

```bash
python load_test.py --url http://127.0.0.1:8001/v1/models/eta:predict \
  --data data/eta_sample.csv --concurrency 1 2 4 8 16 \
  --duration 4 --out partA/loadtest_results.json
```

To compare batch sizes, run the same command separately with `--concurrency 1 --duration 5 --batch 1` and `--batch 100`, using different `--out` filenames. Stop the server using **Ctrl+C** in Terminal 1.

To test two worker processes, restart it with `--workers 2` and run the load generator at concurrency `1 2 4 8 16 32`, saving to `partA/loadtest_results_2workers.json`. Stop that server before moving on.

## 4. Part B — MLflow registry and promotion

From the project root, activate the environment and set a project-local SQLite tracking store:

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
pytest partB -q
python partB/eta_mlflow.py register
python partB/eta_mlflow.py gate
python partB/eta_mlflow.py gate --min-rel-gain 0.60
```

Registration creates `eta-model`, with **`prod` pointing to v1** and **`candidate` pointing to v2**. The gate checks relative MAE improvement, single-row p95 latency, rush-hour MAE and rainy-weather MAE.

For the shadow comparison, open **two terminals** in the project root, activate the environment and set `MLFLOW_TRACKING_URI` in each one:

**Terminal 1 — production:**

```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow.db mlflow models serve \
  -m 'models:/eta-model@prod' -p 5101 --host 127.0.0.1 --env-manager local
```

**Terminal 2 — candidate:**

```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow.db mlflow models serve \
  -m 'models:/eta-model@candidate' -p 5102 --host 127.0.0.1 --env-manager local
```

Check `http://127.0.0.1:5101/ping` and `http://127.0.0.1:5102/ping`, then use another terminal:

```bash
python partB/shadow.py | tee partB/shadow_output.txt
```

This sends the same 200 rows to both servers and reports prediction disagreement and p95 latency. Stop both servers with **Ctrl+C** when finished. Do not rerun `register` unnecessarily against the same database, as it creates additional registry versions.

## 5. Part C — Ray Serve sticky canary

The candidate receives a stable percentage of **customer IDs**, not randomly selected requests. The router uses SHA-256 to keep a customer on the same model. Sending `X-Beta: 1` overrides routing to v2. The candidate can autoscale from one to three replicas; production uses two fixed replicas.

```bash
python partC/verify_ray.py | tee partC/verify_output.txt
```

The VM's verification script is configured for **port 8002**, because port 8000 was already used by a separate project. It starts a 2-CPU Ray instance, deploys the app, runs the verification assertions and shuts Ray down. The checks cover the 20% candidate share across 1,000 customers, repeat stickiness, redeployment, increasing weight to 50% and the beta-header override. Avoid running other servers on port 8002 during this step.

## 6. Part D — Release smoke test

Start either model through Part A's FastAPI service on port 8001. For v1, use `ETA_MODEL=data/eta_v1.joblib`; for v2, use `ETA_MODEL=data/eta_v2.joblib` when starting Uvicorn.

Then, in another terminal, run the matching smoke test:

```bash
python partD/smoke_eta.py \
  --url http://127.0.0.1:8001/v1/models/eta:predict \
  --expect-version v1
```

Change `--expect-version` to `v2` when the v2 service is running. The script checks version, batching, model sanity, invalid input and p95 latency. It returns **exit code 0 for success** and **1 when a check fails**. The four canary rollback criteria are documented in `REPORT.md`.

## 7. Results and submission

On the reported VM, **20 Part A tests**, **11 Part B tests**, **all six Ray verification checks** and **all nine smoke checks for both v1 and v2** passed. The report contains actual performance results; throughput and latency will vary across machines and runs.

For the assignment ZIP, include `REPORT.md` and the required files under `partA/`, `partB/`, `partC/` and `partD/`. Do **not** include `data/`, `.venv/`, model bundles, `mlflow.db` or `mlruns/`. The required archive name is `Module4_DA24B051.zip`.
