"""shadow.py -- shadow comparison of prod vs candidate MLflow servers (Module 4, Part B3).

Start the two servers first (from the assignment root, MLFLOW_TRACKING_URI exported):
    mlflow models serve -m "models:/eta-model@prod"      -p 5101 --env-manager local
    mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local
Then:
    python partB/shadow.py | tee partB/shadow_output.txt

Sends the SAME 200 requests (one row each, first 200 rows of data/eta_fresh.csv) to both
servers. For each row the order (prod first / candidate first) alternates so that neither
server is systematically favoured by warm caches. Reports mean |diff|, % of |diff| > 10 min,
and each server's p50/p95 latency.
"""
import argparse
import time

import numpy as np
import pandas as pd
import requests

FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]


def call(sess, url, row):
    t0 = time.perf_counter()
    r = sess.post(url, json={"dataframe_records": [row]}, timeout=10)
    ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    p = r.json()["predictions"][0]
    return float(p["eta_minutes"]), p["model_version"], ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", default="http://127.0.0.1:5101/invocations")
    ap.add_argument("--cand", default="http://127.0.0.1:5102/invocations")
    ap.add_argument("--data", default="data/eta_fresh.csv")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--threshold", type=float, default=10.0)
    a = ap.parse_args()

    df = pd.read_csv(a.data).head(a.n)
    rows = df[FEATURES].to_dict(orient="records")
    s_prod, s_cand = requests.Session(), requests.Session()
    for r in rows[:5]:                                   # warm-up (not counted)
        call(s_prod, a.prod, r); call(s_cand, a.cand, r)

    out = []
    for i, r in enumerate(rows):
        if i % 2 == 0:
            pp, pv, pms = call(s_prod, a.prod, r); cp, cv, cms = call(s_cand, a.cand, r)
        else:
            cp, cv, cms = call(s_cand, a.cand, r); pp, pv, pms = call(s_prod, a.prod, r)
        out.append(dict(prod=pp, cand=cp, prod_ver=pv, cand_ver=cv, prod_ms=pms, cand_ms=cms))
    res = pd.DataFrame(out)
    res["truth"] = df["eta_minutes"].to_numpy()
    P, C = res["prod"], res["cand"]
    diff = (C - P).abs()

    print(f"Shadow comparison on {len(res)} identical single-row requests from {a.data}")
    print(f"  prod      {a.prod}  -> model_version {sorted(res.prod_ver.unique())}")
    print(f"  candidate {a.cand}  -> model_version {sorted(res.cand_ver.unique())}\n")
    print("| metric | value |")
    print("|---|---|")
    print(f"| (i) mean absolute difference cand vs prod (min) | {diff.mean():.2f} |")
    print(f"| (ii) % requests with |diff| > {a.threshold:g} min | {100 * (diff > a.threshold).mean():.1f} % "
          f"({int((diff > a.threshold).sum())}/{len(res)}) |")
    print(f"| (iii) prod p95 latency (ms) | {np.percentile(res.prod_ms, 95):.1f} (p50 {np.percentile(res.prod_ms, 50):.1f}) |")
    print(f"| (iii) candidate p95 latency (ms) | {np.percentile(res.cand_ms, 95):.1f} (p50 {np.percentile(res.cand_ms, 50):.1f}) |")
    print(f"| max |diff| (min) | {diff.max():.1f} |")
    print(f"| prod MAE vs ground truth on these 200 rows | {(P - res.truth).abs().mean():.2f} |")
    print(f"| candidate MAE vs ground truth on these 200 rows | {(C - res.truth).abs().mean():.2f} |")
    big = res[diff > a.threshold].assign(diff=diff).join(df[FEATURES])
    if len(big):
        print("\nLargest disagreements (top 5):")
        print(big.sort_values("diff", ascending=False).head(5)[
            ["distance_km", "n_stops", "hour", "traffic_index", "rain", "prod", "cand", "truth"]].to_string())


if __name__ == "__main__":
    main()
