"""smoke_eta.py -- release-gate smoke test for an ETA endpoint (Module 4, Part D1).

    python partD/smoke_eta.py --url http://localhost:8000/v1/models/eta:predict --expect-version v1
    python partD/smoke_eta.py --url http://localhost:8000/v1/models/eta:predict --expect-version v2 --max-p95-ms 80
    python partD/smoke_eta.py --url http://127.0.0.1:5102/invocations --format mlflow --expect-version v2
    python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --format ray --expect-version v2 --beta

Exit code 0 if ALL checks pass, 1 otherwise (so a CI/CD pipeline can block the release).
Formats: rest (Part A), mlflow (Part B, /invocations), ray (Part C router; --beta sends X-Beta: 1).

Checks
  1 health          health endpoint answers 200
  2 contract        single valid row -> 200, one finite prediction in a plausible range (0, 1500] min
  3 version         served model_version == --expect-version
  4 batch           5-row batch -> 5 predictions, same order/values as 5 single calls
  5 sanity-distance longer distance never gives a shorter ETA (several base deliveries)
  6 sanity-traffic  heavier traffic never gives a shorter ETA
  7 sanity-stops    more stops never gives a shorter ETA
  8 invalid->422    out-of-range input is rejected with 422 (400 for MLflow, which has no 422)
  9 latency         p95 of 50 sequential single-row requests <= --max-p95-ms
"""
import argparse
import math
import sys
import time
from urllib.parse import urlsplit

import requests

BASES = [
    {"distance_km": 5.0, "n_stops": 2, "hour": 11, "weekday": 1, "traffic_index": 0.2, "rain": 0, "weight_kg": 3.0},
    {"distance_km": 20.0, "n_stops": 8, "hour": 8, "weekday": 3, "traffic_index": 0.6, "rain": 1, "weight_kg": 15.0},
    {"distance_km": 40.0, "n_stops": 12, "hour": 17, "weekday": 4, "traffic_index": 0.8, "rain": 0, "weight_kg": 30.0},
    {"distance_km": 10.0, "n_stops": 4, "hour": 22, "weekday": 6, "traffic_index": 0.1, "rain": 1, "weight_kg": 8.0},
]
TOL = 0.5          # minutes of slack for the monotonicity checks (rounding to 1 decimal)


class Client:
    def __init__(self, url, fmt, beta, timeout=10):
        self.url, self.fmt, self.timeout = url, fmt, timeout
        self.s = requests.Session()
        self.headers = {"X-Beta": "1"} if beta else {}
        p = urlsplit(url)
        base = f"{p.scheme}://{p.netloc}"
        self.health_url = base + ("/ping" if fmt == "mlflow" else "/healthz")

    def body(self, rows):
        if self.fmt == "mlflow":
            return {"dataframe_records": rows}
        b = {"instances": rows}
        if self.fmt == "ray":
            b["customer_id"] = "smoke-test-customer"
        return b

    def post(self, rows):
        return self.s.post(self.url, json=self.body(rows), headers=self.headers, timeout=self.timeout)

    def parse(self, resp):
        """-> (list of predictions, model_version)"""
        j = resp.json()
        if self.fmt == "mlflow":
            preds = j["predictions"]
            return [float(p["eta_minutes"]) for p in preds], preds[0]["model_version"]
        return [float(p) for p in j["predictions"]], j.get("model_version")

    def predict(self, rows):
        r = self.post(rows)
        r.raise_for_status()
        return self.parse(r)


def vary(base, **kw):
    d = dict(base)
    d.update(kw)
    return d


def monotone_check(c, field, low, high):
    """For every base delivery, ETA(field=high) must be >= ETA(field=low) - TOL."""
    bad, ev = [], []
    for b in BASES:
        (lo,), _ = c.predict([vary(b, **{field: low})])
        (hi,), _ = c.predict([vary(b, **{field: high})])
        ev.append(f"{lo:.1f}->{hi:.1f}")
        if hi < lo - TOL:
            bad.append((b, lo, hi))
    return not bad, f"{field} {low}->{high}: ETAs " + ", ".join(ev)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--format", choices=["rest", "mlflow", "ray"], default="rest")
    ap.add_argument("--beta", action="store_true", help="ray only: send X-Beta: 1 (test the candidate arm)")
    a = ap.parse_args()
    c = Client(a.url, a.format, a.beta)
    results = []

    def run(name, fn):
        try:
            ok, ev = fn()
        except Exception as e:                       # any exception is a failed check, not a crash
            ok, ev = False, f"{type(e).__name__}: {e}"
        results.append((name, ok, ev))
        print(f"[{'PASS' if ok else 'FAIL'}] {name:16s} {ev}")

    print(f"Smoke test  url={a.url}  format={a.format}  expect-version={a.expect_version}  "
          f"max-p95-ms={a.max_p95_ms}\n")

    def health():
        r = c.s.get(c.health_url, timeout=5)
        return r.status_code == 200, f"GET {c.health_url} -> {r.status_code}"
    run("health", health)

    def contract():
        r = c.post([BASES[0]])
        if r.status_code != 200:
            return False, f"status {r.status_code}"
        preds, _ = c.parse(r)
        p = preds[0]
        ok = len(preds) == 1 and math.isfinite(p) and 0 < p <= 1500
        return ok, f"200, prediction {p} min"
    run("contract", contract)

    def version():
        _, v = c.predict([BASES[0]])
        return v == a.expect_version, f"served model_version={v!r}, expected {a.expect_version!r}"
    run("version", version)

    def batch():
        rows = [vary(BASES[i % 4], distance_km=d) for i, d in enumerate([30.0, 2.0, 15.0, 60.0, 8.0])]
        preds, _ = c.predict(rows)
        singles = [c.predict([r])[0][0] for r in rows]
        return len(preds) == 5 and preds == singles, f"batch {preds} vs singles {singles}"
    run("batch", batch)

    run("sanity-distance", lambda: monotone_check(c, "distance_km", 5.0, 50.0))
    run("sanity-traffic", lambda: monotone_check(c, "traffic_index", 0.1, 0.9))
    run("sanity-stops", lambda: monotone_check(c, "n_stops", 2, 15))

    def invalid():
        expected = 400 if a.format == "mlflow" else 422
        bad = vary(BASES[0], hour=30) if a.format != "mlflow" else {"distance_km": "far"}
        r = c.post([bad])
        return r.status_code == expected, f"hour=30 / bad type -> {r.status_code} (expected {expected})"
    run("invalid->4xx" if a.format == "mlflow" else "invalid->422", invalid)

    def latency():
        for _ in range(5):
            c.predict([BASES[1]])                      # warm-up
        lat = []
        for i in range(50):
            t0 = time.perf_counter()
            c.predict([BASES[i % 4]])
            lat.append((time.perf_counter() - t0) * 1000)
        lat.sort()
        p95 = lat[int(0.95 * len(lat)) - 1]
        return p95 <= a.max_p95_ms, f"p95 {p95:.1f} ms over 50 requests (limit {a.max_p95_ms} ms, p50 {lat[24]:.1f})"
    run("latency", latency)

    n_ok = sum(ok for _, ok, _ in results)
    print(f"\n{n_ok}/{len(results)} checks passed -> {'RELEASE ALLOWED (exit 0)' if n_ok == len(results) else 'RELEASE BLOCKED (exit 1)'}")
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
