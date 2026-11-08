"""verify_ray.py -- deploys eta_ray on a 2-CPU Ray and verifies the sticky canary (Part C2).
Run from the repo root:  python partC/verify_ray.py | tee partC/verify_output.txt"""
import concurrent.futures as cf
import os
import subprocess
import sys
import time

import pandas as pd
import ray
import requests
from ray import serve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")   # so Ray workers can import eta_ray
from eta_ray import build  # noqa: E402

URL = "http://127.0.0.1:8002/v1/models/eta:predict"
ROW = pd.read_csv(os.path.join(os.path.dirname(HERE), "data", "eta_fresh.csv")).iloc[0][
    ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]].to_dict()
ROW = {k: (int(v) if k in ("n_stops", "hour", "weekday", "rain") else float(v)) for k, v in ROW.items()}
IDS = [f"cust-{i:04d}" for i in range(1000)]
SESS = requests.Session()
ok_count = 0


def call(cid, beta=False):
    r = SESS.post(URL, json={"customer_id": cid, "instances": [ROW]}, headers={"X-Beta": "1"} if beta else {}, timeout=30)
    assert r.status_code == 200, (r.status_code, r.text)
    return r.json()


def arms(ids, beta=False):
    with cf.ThreadPoolExecutor(8) as ex:
        return dict(zip(ids, [j["arm"] for j in ex.map(lambda c: call(c, beta), ids)]))


def check(name, cond, evidence):
    global ok_count
    print(f"[{'PASS' if cond else 'FAIL'}] {name}: {evidence}")
    assert cond, name
    ok_count += 1


def deploy(weight):
    serve.run(build(weight=weight), name="eta", route_prefix="/", blocking=False)
    for _ in range(120):
        st = serve.status().applications["eta"]
        if st.status == "RUNNING":
            break
        time.sleep(1)
    else:
        raise RuntimeError("app did not become RUNNING")
    for _ in range(60):                                   # wait for HTTP route
        try:
            if SESS.get("http://127.0.0.1:8002/healthz", timeout=2).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1)


if __name__ == "__main__":
    ray.init(num_cpus=2, include_dashboard=False, ignore_reinit_error=True, logging_level="ERROR", log_to_driver=False)
    serve.start(http_options={"host": "127.0.0.1", "port": 8002})
    print(f"Ray cluster CPUs: {ray.cluster_resources().get('CPU')}")
    deploy(0.2)
    print("deployments:", {k: v.status.value for k, v in serve.status().applications["eta"].deployments.items()})
    print(f"CPU left after deploy: {ray.available_resources().get('CPU', 0.0):.2f} of 2.00 "
          f"(prod 2x0.25 + candidate 1..3 x0.25 + router 0.25)")

    # (a) share routed to the candidate, measured end to end through HTTP
    first = arms(IDS)
    share = sum(a == "v2" for a in first.values()) / len(IDS)
    check("(a) candidate share within +-4 pp of 0.20", abs(share - 0.2) <= 0.04,
          f"{sum(a == 'v2' for a in first.values())}/1000 customers -> v2 = {share:.3f}")

    # (b) 200 customers get the same arm on a second call
    sub = IDS[:200]
    second = arms(sub)
    same = sum(first[c] == second[c] for c in sub)
    check("(b) stickiness on second call (200 customers)", same == 200, f"{same}/200 same arm")

    # (c) same after redeploying the identical app
    deploy(0.2)
    third = arms(sub)
    same = sum(first[c] == third[c] for c in sub)
    check("(c) stickiness after redeploying identical app", same == 200, f"{same}/200 same arm")

    # (d) weight 0.2 -> 0.5: nobody on the candidate moves back to prod
    deploy(0.5)
    after = arms(IDS)
    on_cand = [c for c in IDS if first[c] == "v2"]
    moved_back = [c for c in on_cand if after[c] != "v2"]
    new_share = sum(a == "v2" for a in after.values()) / len(IDS)
    check("(d) no candidate customer moves back to prod when weight 0.2 -> 0.5", not moved_back,
          f"{len(on_cand)} candidate customers, {len(moved_back)} moved back; new share = {new_share:.3f}; "
          f"{sum(1 for c in IDS if first[c] == 'v1' and after[c] == 'v2')} prod customers added")

    # (e) header override: 50 prod-arm customers (at weight 0.5) forced to the candidate
    deploy(0.2)
    prod_customers = [c for c in IDS if first[c] == "v1"][:50]
    plain = [call(c)["arm"] for c in prod_customers]
    forced = [call(c, beta=True) for c in prod_customers]
    check("(e) X-Beta: 1 forces the candidate for 50 requests",
          set(plain) == {"v1"} and all(j["arm"] == "v2" and j["model_version"] == "v2" for j in forced),
          f"without header arms={set(plain)}, with header arms={set(j['arm'] for j in forced)}, "
          f"versions={set(j['model_version'] for j in forced)}")

    # extra evidence for C3: builtin hash() is salted per process, sha256 bucket is not
    code = ("import sys; sys.path.insert(0, %r); from eta_ray import bucket; "
            "print(hash('cust-0001') %% 1000, round(bucket('cust-0001'), 6))" % HERE)
    outs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": str(s)}).stdout.strip() for s in (1, 2)]
    print(f"hash()%1000 and sha256 bucket in two fresh processes: {outs[0]!r} vs {outs[1]!r}")
    check("(extra) sha256 bucket is stable across processes while hash() is not",
          outs[0].split()[1] == outs[1].split()[1] and outs[0].split()[0] != outs[1].split()[0], "see line above")

    print(f"\nALL {ok_count} CHECKS PASSED")
    serve.shutdown()
    ray.shutdown()
