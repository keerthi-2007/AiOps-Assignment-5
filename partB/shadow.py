"""shadow.py -- send the same 200 single-row requests to prod (:5101) and candidate (:5102), compare.
Run from the repo root while both `mlflow models serve` processes are up."""
import time

import numpy as np
import pandas as pd
import requests

FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
rows = pd.read_csv("data/eta_fresh.csv")[FEATURES].head(200).to_dict(orient="records")
URLS = {"prod": "http://localhost:5101/invocations", "cand": "http://localhost:5102/invocations"}

res = {k: {"pred": [], "lat": [], "ver": set()} for k in URLS}
sess = {k: requests.Session() for k in URLS}
for k in URLS:                                         # warm-up (not counted)
    for r in rows[:5]:
        sess[k].post(URLS[k], json={"dataframe_records": [r]}, timeout=30)
for r in rows:                                         # identical request goes to both
    for k, u in URLS.items():
        t0 = time.perf_counter()
        resp = sess[k].post(u, json={"dataframe_records": [r]}, timeout=30)
        res[k]["lat"].append((time.perf_counter() - t0) * 1000)
        p = resp.json()["predictions"][0]
        res[k]["pred"].append(p["eta_minutes"]); res[k]["ver"].add(p["model_version"])

d = np.abs(np.array(res["prod"]["pred"]) - np.array(res["cand"]["pred"]))
print(f"requests sent to each server        : {len(rows)}")
print(f"versions answering                  : prod={sorted(res['prod']['ver'])} cand={sorted(res['cand']['ver'])}")
print(f"(i)   mean |prod - cand|            : {d.mean():.2f} min")
print(f"(ii)  share differing by > 10 min   : {100 * (d > 10).mean():.1f} % ({int((d > 10).sum())}/{len(d)})")
for k in URLS:
    print(f"(iii) p95 latency {k:5s}              : {np.percentile(res[k]['lat'], 95):.1f} ms "
          f"(p50 {np.percentile(res[k]['lat'], 50):.1f} ms)")
# extra context (labels are available in the fresh file)
y = pd.read_csv("data/eta_fresh.csv")["eta_minutes"].head(200).to_numpy()
for k in URLS:
    print(f"      MAE vs true ETA on these 200 {k:5s}: {np.abs(np.array(res[k]['pred']) - y).mean():.2f} min")
