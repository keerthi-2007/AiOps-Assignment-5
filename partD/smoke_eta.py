"""smoke_eta.py -- release gate: decides whether a freshly started ETA server may take traffic.

  python smoke_eta.py --url http://localhost:8000/v1/models/eta:predict --expect-version v1 [--max-p95-ms 80]
                      [--format rest|ray|mlflow] [--header "X-Beta: 1"]

Exit code 0 = all checks passed, 1 = at least one failed (or the server was unreachable).
--format ray adds a customer_id; --format mlflow uses dataframe_records and accepts 400 for bad input.
"""
import argparse
import math
import sys
import time

import requests

BASE = dict(distance_km=20.0, n_stops=5, hour=11, weekday=2, traffic_index=0.4, rain=0, weight_kg=8.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--format", choices=["rest", "ray", "mlflow"], default="rest")
    ap.add_argument("--header", action="append", default=[], help='extra header "Name: value" (repeatable)')
    ap.add_argument("--n-latency", type=int, default=50)
    a = ap.parse_args()
    headers = dict(h.split(":", 1) for h in a.header)
    headers = {k.strip(): v.strip() for k, v in headers.items()}
    sess = requests.Session()

    def post(rows, raw=None):
        if a.format == "mlflow":
            body = {"dataframe_records": rows}
        else:
            body = {"instances": rows}
            if a.format == "ray":
                body["customer_id"] = "smoke-test"
        return sess.post(a.url, json=raw if raw is not None else body, headers=headers, timeout=10)

    def preds_and_version(resp):
        j = resp.json()
        p = j["predictions"]
        if p and isinstance(p[0], dict):                      # MLflow pyfunc output
            return [x["eta_minutes"] for x in p], p[0]["model_version"]
        return p, j.get("model_version")

    def eta(**kw):
        return preds_and_version(post([{**BASE, **kw}]))[0][0]

    results = []

    def check(name, fn):
        try:
            ok, info = fn()
        except Exception as e:                                # any exception = failed check
            ok, info = False, f"{type(e).__name__}: {e}"
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {info}")

    def c_valid():
        r = post([BASE])
        p, v = preds_and_version(r)
        good = r.status_code == 200 and len(p) == 1 and all(isinstance(x, (int, float)) and math.isfinite(x) and 0 < x < 2000 for x in p)
        return good, f"status={r.status_code} prediction={p}"

    def c_version():
        _, v = preds_and_version(post([BASE]))
        return v == a.expect_version, f"served {v!r}, expected {a.expect_version!r}"

    def c_batch():
        rows = [{**BASE, "distance_km": d} for d in (5.0, 60.0, 25.0)]
        batch = preds_and_version(post(rows))[0]
        singles = [eta(distance_km=d) for d in (5.0, 60.0, 25.0)]
        return len(batch) == 3 and batch == singles, f"batch={batch} singles={singles}"

    def c_dist():
        e = [eta(distance_km=d) for d in (5.0, 25.0, 100.0)]
        return e[0] < e[1] < e[2], f"ETA at 5/25/100 km = {e} (must increase)"

    def c_traffic():
        e = [eta(traffic_index=t) for t in (0.05, 0.5, 0.95)]
        return e[0] <= e[1] <= e[2], f"ETA at traffic 0.05/0.5/0.95 = {e} (must not decrease)"

    def c_stops():
        e = [eta(n_stops=n) for n in (1, 10, 20)]
        return e[0] < e[2], f"ETA at 1/10/20 stops = {e} (more stops must take longer)"

    def c_invalid():
        r = post([{**BASE, "rain": 7}])
        want = (400, 422) if a.format == "mlflow" else (422,)
        return r.status_code in want, f"rain=7 -> HTTP {r.status_code} (want {'/'.join(map(str, want))})"

    def c_empty_batch():
        r = post([])
        want = (400, 422) if a.format == "mlflow" else (422,)
        return r.status_code in want, f"empty batch -> HTTP {r.status_code}"

    def c_latency():
        for _ in range(5):
            post([BASE])                                       # warm-up
        lat = []
        for _ in range(a.n_latency):
            t0 = time.perf_counter()
            post([BASE])
            lat.append((time.perf_counter() - t0) * 1000)
        lat.sort()
        p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        return p95 <= a.max_p95_ms, f"p95 = {p95:.1f} ms over {len(lat)} sequential requests (limit {a.max_p95_ms:g})"

    check("1 valid request returns finite, positive ETA", c_valid)
    check("2 model version matches --expect-version", c_version)
    check("3 batch result equals single-row results (order kept)", c_batch)
    check("4 model sanity: longer distance => longer ETA", c_dist)
    check("5 model sanity: heavier traffic never shortens ETA", c_traffic)
    check("6 model sanity: more stops => longer ETA", c_stops)
    check("7 invalid input is rejected with 422", c_invalid)
    check("8 empty batch is rejected", c_empty_batch)
    check("9 single-row p95 latency within limit", c_latency)

    ok = all(results)
    print(f"\nSMOKE TEST {'PASSED' if ok else 'FAILED'} ({sum(results)}/{len(results)} checks)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.RequestException as e:      # server down / unreachable -> fail the gate
        print(f"[FAIL] could not reach server: {e}")
        sys.exit(1)
